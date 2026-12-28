# BERT-base / ViT-B/16 실행 (CPU + NPU, npu4)

root 배정(contraction 은 NPU, 나머지는 CPU)과 고정비 제거(1 열 설계, PDI 병합, hw context 재사용)를
켠 설정으로 컴파일하고 실행한다. 플래그는 `scripts/docker/run-model.sh` 에 있다.

## 1. 처음 한 번: 환경

호스트 준비(드라이버, Docker, NPU 타임아웃)는
[`USER_GUIDE.md`](../docs/2026-07-06_env_setup/USER_GUIDE.md) Part 1.

```bash
git clone -b root-based-placement https://github.com/ace-knu/iree-amd-aie.git && cd iree-amd-aie
git submodule update --init --recursive
bash build_tools/download_peano.sh
./scripts/docker/build-dev.sh
./scripts/docker/run-dev.sh ./scripts/build/configure.sh
./scripts/docker/run-dev.sh ./scripts/build/build.sh
```

## 2. 모델 받기

ONNX 파일은 GitHub 파일 크기 제한(100 MB) 때문에 git 대신 release `models-v1` 에 있다.

```bash
./models/fetch.sh                      # int8 2 개
./models/fetch.sh bert_fp32 vit_fp32   # bf16 실행용
```

## 3. 실행

```bash
./scripts/docker/run-model.sh bert_int8        # vit_int8, bert_bf16, vit_bf16
./scripts/docker/run-model.sh bert_int8 run    # 다시 컴파일하지 않고 실행만
```

처음에는 모델당 컴파일이 약 7 분 걸린다. 출력의 `exec` 가 모델 로드를 뺀 실행 시간이다.

| 이름 | 입력 | exec (2026-11-18~19 측정) | corr (CPU f32 기준) |
|---|---|---:|---:|
| `bert_int8` | `input_ids` [1,32] | 17.8 ms | 0.832 |
| `vit_int8` | 이미지 [1,3,224,224] | 62.6 ms | 0.988, top-1 같음 |
| `bert_bf16` | `input_ids` [1,32] | 29.1 ms | 0.999 |
| `vit_bf16` | 이미지 [1,3,224,224] | 108 ms | 1.000, top-1 같음 |

`--amdxdna_cmd_chain` 은 켜지 않는다: ViT int8 출력이 틀려진다.
