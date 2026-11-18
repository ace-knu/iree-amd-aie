---
date: 2026-11-16
status: current
topic: NPU 디스패치 고정비(PDI 재적재)를 없애는 4 단계, 열 수별 실행 시간 측정, 열 배치·PDI 묶음 비용 함수
---

# NPU 고정비 제거와 열 배치 비용 함수 (11/16)

브랜치 `fixed-cost` (커밋 `8713fb28`, `90060e1b`, `e6370c0f`, `2ee54f2d`). 측정은 npu4, bf16, batch 1.

## 1. 출발점: 디스패치당 약 2 ms

- rp-on-dev 의 NPU 디스패치는 크기와 무관하게 약 2.0 ms 였다(BERT int8 96 개 x 2 ms = 192 ms / 279 ms).
- 원인: 런타임이 디스패치마다 hw context 를 새로 만들고 지운다(`direct_command_buffer.cc`). 컨텍스트가 바뀌면
  펌웨어가 PDI 를 다시 올리고, 그 비용은 코어 수에 비례한다(팀원 측정 0.06 + 0.06 x 코어 ms, 8 열 32 코어 1.98 ms).
- 같은 컨텍스트를 연속 실행하면 0.1~0.14 ms 다(XRT passthrough 0.108 ms, 우리 matmul 0.14 ms).

## 2. 4 단계와 결과

| 단계 | 내용 | 플래그 |
|---|---|---|
| 1 | 코어 무한 루프 + PDI 바이트 키 컨텍스트 LRU | `--iree-amdaie-enable-infinite-loop-around-core-block=true`, 런타임 `--amdxdna_context_reuse=8` |
| 2 | 초월 함수(erf 등) epilogue 를 CPU 로(반올림류는 NPU 에 남김) | `--iree-amdaie-root-placement-npu-fusion=cheap-elementwise` (스크립트 `--epilogue cheap`) |
| 3 | 디스패치를 좁은 열로 | `--iree-amdaie-num-cols=1` |
| 4 | 설계마다 다른 열에 놓고 PDI 하나로 합침 | `--iree-amdaie-merge-pdis` (+ `-widen`, `-widths=`) |

| 모델 | rp-on-dev | +1 | +2 | +3 | +4 | +넓히기/열 배치 |
|---|---:|---:|---:|---:|---:|---:|
| BERT bf16 (S=32) | 271 ms | 226 | 190 | 70.6 | 42.2 | **31.9** (FC1/FC2 2 열) |
| VGG16 bf16 | 105 ms | 95.8 | - | 멈춤 | - | **85.8** (층별 열, PDI 8 묶음) |

모든 단계에서 출력 정확도는 그대로다(BERT corr 0.99939, VGG corr 0.99994 / top-1 일치).

알게 된 것:
- GELU 를 NPU epilogue 에 두면 스칼라 erf 라 32 코어에서 약 3 ms, 4 코어에서 약 23 ms 다. CPU 디스패치로는 0.22 ms.
- 1 열 고정은 큰 연산에서 실패한다(ViT FC1 166 ms, VGG conv1_2 는 1 열에서 멈춤). 열 수는 디스패치마다 골라야 한다.
- BERT int8 은 무한 루프를 켜면 FC1+GELU 코어 코드가 11.7 -> 20.5 KB 로 16 KB 를 넘어 컴파일 실패(lock 변환이 본문을 펼침).

## 3. 열 수별 실행 시간 측정 (재적재 없음)

같은 크기를 3 번 연속 실행하고 컨텍스트를 재사용한 디스패치만 썼다. 자료 `_local/colcap*/rows2.json`.

| M x K x N | 1 열 | 2 열 | 4 열 | 8 열 |
|---|---:|---:|---:|---:|
| 32x768x768 | 0.30 | 0.26 | 0.17 | 0.16 |
| 128x768x768 | 0.47 | 0.26 | 0.21 | 0.19 |
| 32x768x3072 | 1.60 | 0.86 | 0.50 | 0.37 |
| 512x768x3072 | 10.98 | 4.45 | 2.39 | 1.50 |
| 50176x27x64 (VGG conv1) | 1.36 | 2.03 | 2.21 | 3.48 |
| 50176x576x64 (conv2) | 멈춤 | 4.25 | 3.72 | 4.58 |
| 3136x2304x256 (conv6) | 8.31 | 3.04 | 1.75 | 1.27 |
| 1x25088x4096 (FC1) | 61.1 | 30.1 | 17.1 | 10.4 |

PDI 재적재 비용(재적재 디스패치 - 재사용 디스패치): 1 열 0.38, 2 열 0.60, 4 열 1.07, 8 열 1.96 ms.

경험 규칙:
- 약 75 MMAC 이하(가중치 1.2 MB 이하면 약 150 MMAC), 또는 K 가 아주 작은 경우는 1 열이 열당 가장 효율적.
- 그보다 크면 최소 2 열(1 -> 2 열이 2 배 넘게 빨라짐, 1 열은 L2 512 KB 를 넘는 것으로 추정).
- 입력 활성값이 지배하는 경우(M 수만, N <= 128)는 4 열 이상 이득 없음. 가중치가 지배하는 경우(FC, GEMV)는 8 열까지 열에 비례.

## 4. 비용 함수

결정 변수: NPU 설계(같은 디스패치 함수) d 마다 열 수 w_d (1, 2, 4, 8) 와 PDI 묶음 g_d.

설계 실행 시간 (측정표가 있으면 측정값, 없으면 roofline 근사):

    T_d(w) = t0 + max( MAC / (P w^a),  W_bytes / (Bw w^a),  (A_bytes + O_bytes) / (Ba min(w,2)^a) )
    t0 = 0.1 ms, P = 열당 200 GMAC/s, Bw = 열당 4.0 GB/s, Ba = 열당 8 GB/s, a = 0.8

- bf16 21 크기 x 4 열로 맞춤. 오차 중앙값 17 %, 90 백분위 44 %. 가장 빠른 열 수를 21 개 중 19 개에서 맞힘.

재적재: L(c) = 0.06 + 0.24 c ms (c = 묶음의 열 수).

추론 한 번(순환)의 NPU 비용:

    C = sum_d n_d T_d(w_d) + sum_G entries(G) L(cols(G))

- entries(G) = 실행 순서에서 앞 디스패치가 G 밖이고 지금 디스패치가 G 안인 횟수(순환).
  트랜스포머는 층마다 묶음이 바뀌면 entries 가 층 수배, VGG 같은 단방향 모델은 묶음당 1.
- 제약: 묶음마다 sum w <= 8. 하드웨어 컨텍스트 <= 16. 코어 프로그램 <= 16 KB.

풀이: 설계를 처음 나오는 순서로 놓고 연속 구간을 묶음으로 하는 DP. entries(G) 는 G 만 보고 계산되므로 구간 비용이 분해된다.
구간 안의 열 수는 sum w <= 8 배낭 문제.

검증: VGG 예측 46.0 ms / 실측 47.2 ms. BERT 넓히기 예측 27 ms / 실측 31.9 ms.

## 5. 자동 계획 (`--iree-amdaie-merge-pdis-auto`, 커밋 `9eef1396`)

`AMDAIEPlanColumns` 가 위 비용 함수로 설계별 열 수와 PDI 묶음을 정한다. 측정표는 `--iree-amdaie-cost-table=a.json,...`
(`_local/colcap*/rows2.json` 형식), 없으면 roofline.

| 모델 | 손으로 정한 배치 | 자동 (측정표) | 자동 (roofline 만) | 8 열 각자 |
|---|---:|---:|---:|---:|
| BERT bf16 S=32 | 31.9 ms | **31.3 ms** | - | 190 ms |
| VGG16 bf16 (3 회 번갈아 잰 중앙값) | 87.4 ms | **87.5 ms** | NPU 56.2 ms(8 열과 같음) | 96.5 ms |

roofline 만으로는 VGG 에서 좋은 배치를 못 고른다(오차 중앙값 17 %). 측정표가 핵심이다.

## 6. CPU 경계 비용

NPU matmul 16 개 체인 vs 그 사이마다 CPU 디스패치(exp) 1 개씩(`_local/boundary/`, trace 런타임).

- CPU 디스패치 하나를 끼우면 +0.43 ms. 그중 CPU 계산 0.06 ms, 동기화 약 0.38 ms(경계 한 번 약 0.19 ms).
- trace 켠 값이라 실제보다 클 수 있다. trace 없는 iree-benchmark-module 은 이 모듈에서
  `buffer.cc:247` assertion(amdxdna 버퍼가 아닌 버퍼)으로 죽는다(별도 버그).
- BERT bf16 은 CPU 디스패치 126 개 x 0.38 ms ~ 48 ms 로 trace 호스트 시간(약 43 ms)과 맞는다. 다음 병목.

## 7. int8 (11/17 정정)

11/16 에 적은 "cheap 이 int8 을 해결" 은 틀렸다. 당시 cheap 규칙은 math 연산이 있는 epilogue 를 모두 CPU 로 보내서
재양자화(`math.roundeven`)까지 빠졌고, NPU 는 i32 를 내는 맨 matmul 만 남았다(에필로그 소실, 지난주와 다른 구성).

고친 것:
- cheap 규칙에서 반올림류(roundeven, round, floor, ceil, trunc)는 cheap 으로 본다. GELU(erf) 만 CPU 로 간다.
- CPU 로 보낸 초월 함수 epilogue 에 `amdaie.host_epilogue` 를 달고, bias 접기(`AMDAIEFoldBiasIntoReduction`)는
  그것을 NPU 에 붙은 것처럼 본다. 안 그러면 GELU 가 CPU 로 가는 순간 FC2 의 bias 가 K 로 접히고
  재양자화가 빠져 FC2 구성까지 바뀐다.

NPU 디스패치 구성 비교(지난주 elementwise vs 지금 cheap, 디스패치 함수의 linalg/arith/math 연산열, `_local/fixedcost/sig.py`):
96 = 96, 84 개 동일. 다른 것은 FC1 12 개뿐이다.
- 지난주 FC1: matmul(bias 를 K 로 접음, K=800) + bias + GELU + 재양자화
- 지금 FC1: matmul(K=768) + 재양자화. 역양자화 + bias + GELU + 재양자화는 CPU 디스패치 1 개(층마다 +1).

| BERT int8 S=32 | exec | 고유 PDI | NPU / CPU 디스패치 | 정확도 |
|---|---:|---:|---|---|
| rp-on-dev (지난주) | 279 ms | 96 | 96 / 88 | corr 0.82145 |
| 지난주 구성 + 무한 루프 8 열 | 컴파일 실패(FC1 20.5 KB) | | | |
| 지난주 구성 + 1 열 + 자동 합치기 | 255 ms | 15 | 96 / 64 | corr 0.82145 (FC1+GELU 1 열 15~18 ms x 12) |
| 지난주 구성 + 4 열 | 232 ms | 96 | 96 / 64 | corr 0.82145 (FC1+GELU 9 ms) |
| GELU 만 CPU + 재사용 (8 열) | 226 ms | 96 | 96 / 100 | corr 0.82876 |
| GELU 만 CPU + 1 열 + 자동 합치기 | **76.4 ms** | 15 | 96 / 76 | corr 0.82876 |

- corr 이 0.82145 -> 0.82876 으로 바뀐 것은 FC1 의 bias 접기가 없어져 원래 모델의 재양자화 한 단계가 살아났기 때문.
- 76.4 ms 의 NPU 77 ms 중 43 ms 가 PDI 재적재 15 번(약 2.9 ms/번), 나머지가 계산.
  층별 scale 상수가 디스패치 코드에 박혀 96 개 디스패치가 모두 다른 설계라서 PDI 가 15 개로 갈린다.
  bf16(설계 6 개, PDI 1 개, 31 ms)과의 차이가 이것이다. 다음 일: scale 상수를 디스패치 밖(런타임 인자)으로 빼서 층끼리 설계 공유.

## 7.1 층별 재양자화 상수 빼기 (`--iree-amdaie-lift-core-constants`, 11/17)

층마다 다른 재양자화 scale 이 코어 코드에 즉치값으로 박혀 같은 모양의 디스패치도 PDI 가 달랐다.

- `AMDAIEIntegerRequantization` 을 코어 lowering 앞쪽에서 한 번 더 돌려 f32 scale 을 정수 곱셈 계수 M 과
  시프트 n 으로 바꾸고, scale 에 따라 달라지는 상수(M, n, 2^n-1, 2^(n-1))에 `amdaie.lift` 를 단다.
  (f32 상수를 그대로 빼면 정수화가 막혀 소프트 float 나눗셈이 남는다: .text 4.5 -> 7.5 KB.)
- `AMDAIELiftCoreConstants`: 코어마다 i64 버퍼(`lifted_<col>_<row>`, 데이터 메모리)를 만들고 상수를 그 버퍼 load 로
  바꾼다. load 는 값을 쓰는 linalg.generic 바로 앞에 둔다. 무한 루프 시작에 두면 코어가 이전 실행을 끝내자마자
  다음 디스패치가 값을 쓰기 전에 읽어 한 층 앞의 값을 쓴다(corr 0.013 이 그 증상).
- `AMDAIEWriteLiftedConstants`: 버퍼 주소가 정해진 뒤, 각 버퍼에 값을 쓰는 BlockWrite 를 디스패치의
  npu 명령열(txn) 맨 앞에 붙인다. 코어당 32 바이트(+16 바이트 헤더).
- PlanColumns 는 f32 상수만 다른 디스패치를 같은 설계로 센다.

FC2 두 층(104, 117) 단독 컴파일: 코어 ELF, CDO, PDI 가 바이트 동일, .text 4464 -> 4976 바이트.

| BERT int8 S=32 (GELU 만 CPU, 1 열 + 자동 합치기) | exec | 고유 PDI | NPU 재적재 | 정확도 |
|---|---:|---:|---|---|
| 상수 그대로 | 76.4 ms | 15 | 15 번, 43 ms | corr 0.82876 |
| 상수 빼기 | **57.9 ms** | 2 | 5 번, 13 ms | corr 0.82876, maxabs 1.09 (같음) |

| + 같은 모양 contraction 의 bias 행 수 맞춤 | **48.5 ms** | 1 | 1 번(첫 적재), 3.3 ms | corr 0.82876 (같음) |

bias 행 수: K 접기는 bias 를 acc 단위 i8 행 B = ceil(max|round(bias / s_acc)| / 127) 개로 나누고 K + B 를 32 의
배수로 올린다. 층마다 bias 크기가 달라 대부분 K=800(B<=32)이지만 일부 층은 832(B 33~64)가 되어 다른 설계였다.
이제 같은 모양(연산, 활성값/가중치 타입, K 차원)의 contraction 은 그중 가장 큰 K 로 맞춘다(그 층들은 0 행 32 개 추가).
NPU 시간 50 ms 는 이제 재적재가 아니라 계산이다: 디스패치당 약 0.5 ms(1 열, bf16 표로 계획). int8 측정표가 다음.

## 7.2 GELU 를 NPU 로 되돌리기: gelu ukernel (11/18)

CPU 기준(같은 numeric 플래그, `--devices local-host`, 11/18): BERT bf16 11.1 ms, BERT int8 9.9 ms, VGG16 bf16 75.2 ms.
BERT int8 의 CPU 섬은 층당 4 개(softmax, add+LN, GELU, add+LN)이고 섬 하나의 왕복이 약 0.38 ms 다.
LN 과 softmax 는 CPU 가 낫다고 측정해 둔 것이라 그대로 두고, NPU 에서 느려서 CPU 로 보냈던 GELU 를 되돌린다.

- NPU GELU 가 느렸던 이유: `AMDAIEVectorization` 이 truncf 가 아닌 elementwise 를 벡터화하지 않아(issue #594)
  erf 다항식이 스칼라 소프트 float(`__mulsf3`, `__divsf3`)로 돈다.
- peano(aie2p)는 일반 LLVM 벡터 연산을 거의 내리지 못한다(아래 표). 벡터 연산은 intrinsic(aie_api)이어야 한다.
- `uKernels/npu4/peano/gelu.cc`: i32 누적값 -> x = acc * inScale -> tanh 형 GELU(bf16, fp32 누산기, 하드웨어 `vtanh`)
  -> int8(round-half-even, 포화). LUT 없음. 16 lanes 당 약 70 bundle.
- `matchGeluRequant`(AMDAIEUtils): 양자화 GELU epilogue 를 찾고 scale 을 뽑는다. ApproximateMathFunctions 는
  `ukernels` 에 `gelu` 가 있으면 그 erf 를 펼치지 않고, LowerToUKernels 가 epilogue 전체를 ukernel 호출로 바꾼다.
  켜기: `--iree-amdaie-enable-ukernels=gelu`(스크립트 `--ukernel gelu --epilogue elementwise`).
- 층마다 다른 scale(inScale, 0.5/outScale, zp)은 `amdaie.lift` f32 상수로 넘기고, LiftCoreConstants 가 f32 도
  i64 칸의 하위 word 로 옮긴다(로드 후 trunci + bitcast). 이것 없이는 FC1 12 개가 서로 다른 PDI 가 되어
  2~12 층 FC1 이 1 열짜리 PDI 11 개로 갈라지고 층마다 재적재 2 번(73.3 ms)이었다.

| BERT int8 S=32 (1 열 + 자동 합치기 + 상수 빼기) | exec | 고유 PDI | NPU / CPU 디스패치 | FC1 | corr |
|---|---:|---:|---|---:|---|
| GELU CPU | 48.5 ms | 1 | 96 / 76 | 0.79 ms + CPU GELU | 0.82876 |
| GELU ukernel, scale 코드 안 | 73.3 ms | 12 | 96 / 64 | (재적재 포함) | 0.82327 |
| GELU ukernel + scale 빼기 | **40.8 ms** | 1 | 96 / 64 | **0.31 ms** | 0.82327 |

- FC1 이 0.79 -> 0.31 ms 인 것은 열 배치가 아니다(두 빌드 모두 FC1 2 열, 나머지 배치도 같음).
  GELU CPU 빌드의 FC1 epilogue 는 정수 재양자화인데 스칼라 i64(원소마다 `sext`, `mul i64` = `__muldi3`, `ashr`,
  clamp)이고, gelu ukernel 은 재양자화까지 벡터로 한다. 차이 0.48 ms / 코어당 12K 원소 = 원소당 약 40 ns.
- 따라서 int8 의 다른 NPU 디스패치(QKV, QK^T, PV, 출력 투영, FC2)의 재양자화도 전부 스칼라다. 추정 10~17 ms.

peano(aie2p) 의 일반 LLVM 벡터 연산 legalize(16 lanes, clang `ext_vector_type`):

| 연산 | 결과 |
|---|---|
| i32 add | 됨 |
| i32 mul, ashr, min/max, i32 -> i8, i64 mul, i32 -> i64 | 실패 |
| f32 mul/add, i32 -> f32, f32 -> bf16, bf16 mul, f32 -> i32 | 실패 |
| `__builtin_aie2p_tanh` (`llvm.aie2p.tanh`) | 됨(`vtanh`) |

epilogue 를 벡터로 만드는 길:

- A. 컴파일러 경로 전체: elementwise 벡터화 -> 하드웨어 폭(16/32)으로 쪼개기 -> aievec elementwise 연산 ->
  intrinsic. upstream mlir-aie 의 aievec(mul/add/min/max/cmp/sel/ups/srs/bf16 변환)을 aie2p 로 옮기는 일. 나중에.
- B. 재양자화만: 벡터 곱(aievec 에 추가) -> srs(shift + 반올림 + 포화). ukernel 없이 모든 int8 재양자화가
  벡터가 되고 A 의 첫 단계다. 7.3 에서 했다.
- C. epilogue 종류별 ukernel(재양자화, 재양자화+ReLU, GELU). 가장 빠르지만 새 종류마다 C++ 가 필요하다.

## 7.3 재양자화 벡터화 (`--iree-amdaie-vectorize-requantization`, 11/18)

- `AMDAIEVectorizeRequantization`(코어 코드, buildConvertVectorToAIEVec 직후): `matchRequant`(i32 -> * scale ->
  roundeven -> clamp(-128, 127) -> i8, zp 0) generic 을, 두 피연산자에 연속인 끝 차원 묶음(패킹된 8x8 타일)이
  16 의 배수일 때 16 lanes 루프로 바꾼다: `aievec.mul_elem`(i32 x splat i16 M -> acc64) 후 `aievec.srs`(n).
  M / 2^n 은 15 비트 M 으로 scale 에 가장 가까운 값(상대 약 3e-5, 정수 재양자화의 31 비트보다 거칠다).
- aievec/XLLVM 에 추가: `aievec.mul_elem`(aie2p: aie_api 의 int32 x int16 곱과 같은 방식, vshuffle 로 16 비트 반쪽을
  나눠 16x16 MAC 2 번, conf 859 / 1370), aie2p srs(`I512.v32.acc64.srs` + `pack.I512.I8.I16`),
  `set.ctrl.reg`(srs 마다 반올림 모드 12 = round half to even, 포화 1 을 쓴다).
- M 과 n 은 `amdaie.lift`. LiftCoreConstants 가 i16/i32 도 받고(로드 후 trunci), 바깥 루프의
  `amdaie.lift_anchor` 앞에서 한 번 읽는다.
- 버그 하나: 처음엔 PDI 36 개(136 ms). 뒤따르는 IntegerRequantization(tagLift)의 패턴 드라이버가
  `vector.broadcast(M 상수)` 를 splat 상수로 접어 표시가 사라졌다. tagLift 일 때 접기와 상수 CSE 를 끈다.
- 검증(NPU 단독, 32x768x768 matmul + 재양자화, 임의 i8 입력, numpy 정답): 스칼라 0 / 24576 불일치,
  벡터 1 / 24576(1 LSB, 15 비트 M).

| BERT int8 S=32 (1 열 + 자동 합치기 + 상수 빼기) | exec | 고유 PDI | NPU / CPU | corr (fp32 기준) |
|---|---:|---:|---|---|
| GELU CPU | 48.5 ms | 1 | 96 / 76 | 0.82876, maxabs 1.09 |
| + gelu ukernel | 40.8 ms | 1 | 96 / 64 | 0.82327, maxabs 1.13 |
| + 재양자화 벡터화 | 27.0 ms | 1 | 96 / 64 | 0.82400, maxabs 2.81 |
| + PV 의 이중 재양자화 | **21.3 ms** | 1 | 96 / 64 | 0.83199, maxabs 1.6 |

- PV 의 epilogue 는 재양자화가 두 번이다: q1 = clamp(round(acc * s1 / s2)), q2 = clamp(round(q1 * s2 / s2)).
  ONNX 의 Q -> DQ -> (reshape/transpose) -> Q 가 융합된 것으로 두 번째는 항등이다(|q| <= 128 이면 q * s / s 는 f32
  에서 1 ulp 안이라 반올림하면 q). `matchRequant` 는 처음엔 sitofp(i32 입력)에서 시작하는 한 덩어리만 알아 PV 가
  스칼라로 남았다(0.69 ms, CPU 0.17 ms). scale 곱이 1 이고 입력이 i8 인 재양자화는 건너뛴다. PV 0.69 -> 0.11 ms.
  검증: 위 단독 테스트에 항등 재양자화를 붙여도 스칼라 0, 벡터 1 / 24576 불일치.
- CPU 전용(9.7 ms)과 연산별 비교(trace 중앙값, 2~12 층, CPU / NPU): Q/K/V 0.13~0.18 / 0.19~0.21,
  QK^T 0.17 / 0.10, PV 0.17 / 0.11, 출력 투영 0.19 / 0.23, FC1(+GELU) 0.40 / 0.33, FC2 0.33 / 0.32 ms. NPU 숫자에는 디스패치당 고정
  비용(재사용 시 약 0.1 ms)이 들어 있고 NPU 는 1 열(4 코어)이다. 남은 차이는 연산보다 디스패치 고정 비용과 CPU 경계.

- QKV 디스패치 약 0.45 -> 0.23~0.26 ms, 출력 투영 0.43 -> 0.25 ms.
- 이 int8 BERT 는 출력이 작은 변화에 크게 흔들린다: GELU CPU 와 gelu ukernel 출력끼리도 corr 0.83, 위 셋끼리
  0.83~0.84. fp32 기준 corr 은 셋 다 0.82~0.83 이다. maxabs 가 2.81 로 커진 원인은 아직 보지 않았다.
- A 의 경로(벡터화 -> aievec op -> aie2p intrinsic)가 한 연산에서 동작한다. add, min/max, cmp/sel, float 변환 등을
  같은 방식으로 늘리면 일반 경로가 된다.

## 7.4 디스패치 고정 비용과 cmd_chain (11/18)

- `normal_run` 에 임시 trace 구간을 넣어 쪼갠 BERT int8 NPU 디스패치(중앙값, trace 빌드): 명령열 BO 할당 + 복사 +
  sync 약 1 us, command 구성 8 us, 제출 후 완료 대기(`submit_and_wait`) 179 us, 디스패치 전체 219 us.
  가장 작은 QK^T(약 0.8 M MAC)도 약 100 us 라 디스패치당 약 100 us 가 연산과 무관한 바닥이다.
  패치는 `_local/fixedcost/disp/fc_zones.patch`(커밋 안 함).
- 추론 1 회마다 NPU 버퍼 할당/해제 86 회(trace 중앙값 각 16 us). `--device_allocator=caching` 은 amdxdna 에서 segfault.
- `--amdxdna_cmd_chain=1`(팀원 구현, 옵트인): command buffer 안의 디스패치를 ERT_CMD_CHAIN 하나로 제출. BERT int8
  21.3 -> 18.2 ms(제출 96 -> 36 회, 출력 바이트 동일). 제출 왕복이 약 50 us/회로 보인다.
- cmd_chain 의 순서 문제 하나를 고쳤다: chain 모드는 디스패치를 end() 까지 미루는데 같은 command buffer 의
  fill/copy/update 는 기록 즉시 호스트에서 돈다. 그 앞에 쌓인 chain 을 먼저 제출한다(`direct_command_buffer.cc`).
- **cmd_chain 은 VGG int8(corr 0.12), VGG bf16(NaN), ViT int8(corr 0.07)의 출력을 틀리게 한다.** BERT 두 개와
  ViT bf16 은 맞다. 위 수정을 빼도 같아서 원래 구현의 문제다. chain 경로는 I/O 주소를 컴파일러의 host patch
  table 로 명령열 BD 에 직접 쓰는데, 그 부분을 의심한다(미확인). 고칠 때까지 쓰지 않는다.

## 7.5 6 조합, 같은 수정 수준 (11/18)

같은 수정 수준: int8 은 gelu ukernel + 재양자화 벡터화, bf16 은 gelu ukernel(bf16 형태, 아래), 둘 다 GELU 를
FC1 에 붙여 NPU(`--epilogue elementwise`). 공통: 1 열 + 자동 계획/합치기(측정표 3 개), 상수 빼기, 무한 루프 +
`--amdxdna_context_reuse=8`. cmd_chain 없음. 10 회 중앙값.

- bf16 gelu ukernel: `matchGeluTruncF`(f32 -> x * 0.5 * (1 + erf(x / sqrt2)) -> truncf bf16)를 `gelu_bf16`(f32 를 bf16
  으로, tanh 형, `vtanh`, round half to even)으로. 층별 상수 없음. 단독 검증(32x768x3072, numpy erf GELU 기준):
  ukernel corr 0.99986 maxabs 0.0197, 스칼라 erf 0.99995 / 0.0115.
- VGG int8 의 NPU 디스패치 16 개는 epilogue 가 없다(matmul 만, i32 출력). bias, 재양자화, ReLU 는 CPU.

| 모델 | 지난주 (rp-on-dev) | 오늘 | CPU 전용 | NPU / 고유 PDI | corr (CPU 기준) |
|---|---:|---:|---:|---|---|
| BERT int8 | 279 ms | **21.3 ms** (chain 19.0) | 9.9 ms | 96 / 1 | 0.83199 |
| BERT bf16 | 271 ms | **29.1 ms** (chain 25.8) | 11.1 ms | 96 / 1 | 0.99911, top-1 같음 |
| ViT int8 | 635 ms | **243 ms** | 105 ms | 96 / 1 | 0.988~0.990, top-1 같음 |
| ViT bf16 | 544 ms | **206 ms** | 145 ms | 97 / 2 | 0.99972, top-1 같음 |
| VGG16 int8 | 127 ms | **116 ms** | 62.9 ms | 16 / 7 | 1.00000 |
| VGG16 bf16 | 105 ms | **86.3 ms** | 75.2 ms | 16 / 8 | 0.99994 |

- BERT bf16 은 GELU CPU 때(같은 vmfb 재측정 32.7 ms, chain) 대비 약 7 ms 빨라졌고 CPU 디스패치 114 -> 102.
  11/18 오전의 38.1 ms(5 회)는 측정 흔들림이었다(같은 vmfb 10 회 재측정 35.1 / chain 32.7 ms).
- ViT int8 기준 출력은 저장된 CPU 기준이 두 종류(컴파일 설정별)라 corr 이 0.988 / 0.990.
- ViT bf16 의 patch embedding conv 는 강등 버그 우회(`--iree-amdaie-demote-convolutions=false`)로 CPU f32.
  포크 `DemoteContractionInputs.cpp:90` 은 아직 `getPrunedAttributeList`(업스트림 수정 `1d34a283f` 미반영).

## 8. 남은 것

- (나중에 고려) bias 를 K 로 접지 않고 scale 처럼 명령열(txn)로 코어 데이터 메모리에 쓰기.
  장점: K/MAC 그대로, 재양자화 왕복을 생략하는 근사가 없음, bias 크기와 무관하게 설계 공유.
  비용: bias 는 N 개(i32, FC1 12 KB, 프로젝션 3 KB)라 코어별로 맡은 N 구간만 써야 하고(데이터 메모리 여유 약 15 KB),
  디스패치마다 KB 단위 쓰기가 명령열에 들어간다. 상수 텐서가 세 번째 DMA 입력이 되지 않게 코어 안 상수로 남긴 뒤
  lift 하는 경로가 필요. 먼저 txn 쓰기 속도(KB 당 시간)를 잴 것.
- CPU 경계 비용을 이기종 배정 비용 함수에 넣기(재양자화를 CPU 로 빼는 것도 지금은 규칙이지 비용 판단이 아님).
- int8 측정표(지금 int8 자동 계획은 bf16 표를 근사로 씀). attention(QK^T, PV) 측정표.
- 6 조합(BERT/ViT/VGG x int8/bf16) 전체를 자동 계획으로 다시 재기.
- executable 중복 제거를 켜면 `memref.subview ... non-zero base offset` 컴파일 오류(별도 버그).
