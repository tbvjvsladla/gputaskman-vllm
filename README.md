# gputaskman-vllm

**vLLM이 GPU 메모리를 얼마나 차지하고, 그중 얼마를 KV 캐시로 쓰는지 터미널에서 확인합니다.** 여러 서버가 실행 중이라면 YAML에 필요한 서버만 적어 두세요. 방향키로 모델별 내역을 볼 수 있습니다.

![DGX Spark의 Qwen4-35B-A3B에서 대기 중과 요청 처리 중의 메모리 구성 비교. KV 캐시 16 GB 중 사용량이 0 MB에서 2.64 GB로 늘었습니다.](assets/kv-cache.svg)

위 그림은 DGX Spark에서 같은 서버를 두 번 관측한 결과입니다. 요청을 처리하는 동안에도 모델 가중치는 67.54 GB, KV 캐시 할당량은 16 GB로 같았습니다. 이미 확보한 캐시에서 **사용 중인 공간**(초록색)이 2.64 GB로 늘고 남은 공간(황갈색)은 13.36 GB로 줄었습니다.

[설치](#설치) · [Docker 서버 한 대](#docker-서버-한-대) · [여러 서버](#여러-서버) · [메모리 읽기](#메모리-읽기) · [문제 해결](#문제-해결)

## 설치

Python 3.11 이상과 [uv](https://docs.astral.sh/uv/)가 필요합니다. 아래 명령은 Linux와 WSL의 Bash 기준입니다. GPU를 확인할 수 있는 호스트에서 실행하세요.

```bash
uv tool install git+https://github.com/tbvjvsladla/gputaskman-vllm.git
gputaskman-vllm --version
gputaskman-vllm
```

이 패키지는 `gputaskman-vllm`, `gputaskman`, `gtm` 세 명령을 제공합니다. 원본 `gputaskman`을 이미 설치했더라도 아래처럼 프로젝트 가상환경에서 실행하면 기존 명령을 그대로 쓸 수 있습니다.

<details>
<summary>저장소를 복제해서 실행하기</summary>

```bash
git clone https://github.com/tbvjvsladla/gputaskman-vllm.git
cd gputaskman-vllm
uv sync --locked
source .venv/bin/activate
gputaskman-vllm
```

이후 예제도 같은 터미널에서 실행하세요. 가상환경을 종료할 때는 `deactivate`를 입력합니다.

</details>

## 자동 탐색과 YAML 설정

![터미널에서 자동 탐색으로 시작한 뒤 Docker 이름과 포트를 확인하고 저장한 YAML로 실행하는 순서](assets/quickstart.svg)

| 실행 방법 | 화면에서 볼 수 있는 정보 |
| --- | --- |
| `gputaskman-vllm` | 로컬 GPU와 프로세스를 자동으로 찾습니다. vLLM 프로세스와 API를 연결할 근거가 부족하면 `[signature]`만 표시할 수 있습니다. |
| `gputaskman-vllm --config 파일.yaml` | 지정한 vLLM 서버의 모델명, 캐시 사용률, 요청 수를 조회합니다. 시작 로그까지 연결하면 가중치와 CUDA Graph 등 로그에 남은 내역도 확인할 수 있습니다. |

기본 실행은 현재 폴더나 홈의 YAML, `GPUTASKMAN_CONFIG`를 읽지 않습니다. `--config`를 주면 기존 YAML에 `auto_detect: true`가 있어도 지정한 vLLM 서버만 상세히 조회합니다. 다른 프로세스의 측정값은 GPU 사용량에 포함됩니다.

## Docker 서버 한 대

### 1. 컨테이너 이름과 외부 포트 확인

```bash
docker ps --format "{{.Names}}  {{.Ports}}"
```

예를 들어 다음과 같이 표시된다면 호스트에서 접속할 포트는 **8902**, 시작 로그를 읽을 컨테이너는 **muse036-trial**입니다. 컨테이너 안에서 쓰는 포트는 8000입니다.

```text
muse036-trial  0.0.0.0:8902->8000/tcp
```

### 2. YAML 작성

![YAML에서 name은 표시 이름, url은 호스트 주소, docker_container는 docker ps에 나온 컨테이너 이름입니다.](assets/docker-config.svg)

아래 명령은 `usr_config/4090-single.yaml`을 만듭니다. 같은 이름의 파일이 있으면 덮어쓰므로 기존 설정을 보관하려면 파일명을 바꾸세요.

```bash
mkdir -p usr_config
cat > usr_config/4090-single.yaml <<'YAML'
vllm:
  endpoints:
    - name: Muse-Glimmer-1.5-30B
      url: http://127.0.0.1:8902
      docker_container: muse036-trial
      gpu_index: 0
      timeout_s: 2.0
YAML
```

- `name`은 화면에서 구분하기 쉬운 이름을 붙이면 됩니다. `docker_container`는 실제 컨테이너 이름과 일치해야 합니다.
- `url`에는 서버의 기본 주소를 적습니다. 모니터가 `/v1/models`와 `/metrics`를 각각 조회하므로 끝에 `/v1`을 붙이지 마세요.
- `gpu_index`는 관측할 GPU 번호입니다. `gputaskman-vllm --list-gpus`로 확인하세요. `timeout_s`는 API 응답을 기다리는 시간(초)입니다.

저장소 안에서는 [usr_config/example.yaml](usr_config/example.yaml)을 복사해 쓰세요. 이 폴더에서는 예제만 Git이 추적합니다. 다른 폴더에 저장해도 상대 경로와 절대 경로 모두 사용할 수 있습니다. 그때는 해당 폴더의 Git 설정을 확인하세요.

### 3. 실행하고 결과 확인

```bash
gputaskman-vllm --config usr_config/4090-single.yaml
```

방향키로 모델 이름이 보이는 행을 선택하고 `vLLM Memory Breakdown`을 확인하세요. 아래는 RTX 4090에서 같은 서버의 **컨테이너 이름만 바로잡기 전후**입니다.

| 화면 항목 | 이름이 틀렸을 때 | 이름을 고친 뒤 |
| --- | ---: | ---: |
| Model Weights | N/A | 16.63 GB |
| KV Cache Allocated | 4.30 GB | 4.30 GB |
| CUDA Graph | N/A | 440 MB |
| 확인한 항목의 합계(profile) | 4.30 GB | 21.36 GB |
| 장치 전체 사용량(Device VRAM) | 22.44 GB | 22.44 GB |

API만 연결했을 때도 KV 캐시 할당량은 보였습니다. Docker 로그까지 읽자 가중치와 CUDA Graph에 쓴 메모리도 보였습니다. **21.36 GB는 확인한 항목의 합계**입니다. 이 화면에서는 서버와 GPU 프로세스를 연결하지 못해 `Process VRAM`이 `N/A`로 남았습니다. 장치 전체와의 차이를 이 서버의 사용량으로 간주하지 않습니다.

## 여러 서버

서버마다 `endpoints`에 항목을 하나씩 추가합니다. 다음은 한 호스트에서 채팅, 음성 인식, 음성 합성 서버를 함께 실행하는 예입니다. 포트와 컨테이너 이름은 각 환경에 맞게 바꾸세요.

```yaml
vllm:
  endpoints:
    - name: Chat
      url: http://127.0.0.1:8080
      docker_container: chat-server
    - name: Whisper
      url: http://127.0.0.1:8082
      docker_container: whisper-server
    - name: TTS
      url: http://127.0.0.1:8083
      docker_container: tts-server
```

위 설정을 `usr_config/multi.yaml`로 저장한 뒤 실행합니다.

```bash
gputaskman-vllm --config usr_config/multi.yaml
```

Docker가 포트를 전달하면 호스트에서 보이는 PID와 서버가 바로 연결되지 않을 수 있습니다. 이때 설정한 서버는 `C:1`, `C:2`, `C:3`처럼 별도 행에 나타납니다. 같은 서버의 PID 행과 설정 행을 더하면 메모리를 중복 계산할 수 있습니다.

### 파일 로그와 인증이 필요한 서버

직접 실행한 vLLM의 시작 로그를 파일로 저장했다면 `docker_container` 대신 `log_path`를 지정합니다. 상대 경로는 YAML 파일이 있는 폴더를 기준으로 해석합니다. API 키가 필요하면 `api_key_env`에 키를 담은 환경변수 이름을 적으세요. 인증이 필요 없으면 해당 줄을 생략합니다.

```yaml
vllm:
  endpoints:
    - name: local-chat
      url: http://127.0.0.1:8000
      log_path: ./logs/chat.log
      api_key_env: VLLM_API_KEY
```

원격 서버라면 모니터에서 접속할 수 있는 주소를 사용합니다. `127.0.0.1`과 로그 파일 경로는 모니터를 실행하는 컴퓨터 기준입니다. 원격 API 주소만으로는 그 서버의 GPU 사용량을 직접 측정할 수 없습니다.

## 메모리 읽기

| 화면 항목 | 읽는 법 |
| --- | --- |
| Model Weights · 파랑 | 모델을 불러올 때 시작 로그에 기록된 가중치 크기입니다. |
| Activation Peak · 하늘색 | 초기화 중의 최대 활성화 메모리입니다. 현재 요청의 실시간 사용량과 구분하세요. |
| KV Cache Used · 초록 | 할당량과 사용률로 계산합니다. 이전 요청에서 남은 프리픽스 캐시도 포함할 수 있습니다. |
| KV Cache Unused · 황갈색 | 이미 확보한 캐시 중 비어 있는 공간입니다. 다른 프로그램이 쓸 수 있는 여유 VRAM과 다릅니다. |
| Other / Runtime · 회색 | 프로세스 측정값과 세부 내역을 대조할 수 있을 때 표시하는 나머지입니다. CUDA Graph가 별도로 표시될 수도 있습니다. |

**KV Cache Used + KV Cache Unused = KV Cache Allocated**입니다. 사용률을 모르면 합계만 표시할 수 있습니다. 측정한 0은 `0 MB`, 확인할 수 없는 값은 `N/A`로 구분합니다.

### RAM과 VRAM 구분하기

- **RTX 4090·5090**에서는 `Device VRAM`이 GPU 전용 메모리 사용량이고, `System`의 RAM은 운영체제가 보고한 시스템 메모리입니다. WSL에서는 프로세스별 수치가 제한될 수 있습니다.
- **DGX Spark(GB10)**에서는 CPU와 GPU가 물리 메모리를 공유합니다. `Unified`와 `System`의 RAM은 집계 범위가 다르므로 둘을 더하지 마세요.

YAML은 서버별 API와 로그를 연결해 **어느 모델이 메모리를 어디에 쓰는지** 파악하는 데 도움이 됩니다. 운영체제의 RAM 측정 정밀도나 드라이버가 제공하는 PID 정보는 그대로입니다.

## 화면 조작과 기록

| 키 | 동작 |
| --- | --- |
| `↑` / `↓` | 프로세스 또는 설정한 서버 선택 |
| `l` | GPU 요약, 프로세스 목록, 상세 화면의 배치를 네 가지 순서로 전환 |
| `m` / `c` | 간략·상세 화면 전환 / 차트 변경 |
| `s` / `a` | 정렬 기준 변경 / 전체 프로세스 표시 전환 |
| `p` / `?` / `q` | 갱신 일시 정지·재개 / 도움말 / 종료 |

현재 상태를 한 번만 출력하려면 `--once`, 자동화에는 `--json`을 사용합니다. JSON의 `llm.vllm_memory`에 항목별 출처와 측정 시점이 담깁니다.

```bash
gputaskman-vllm --config usr_config/4090-single.yaml --once
gputaskman-vllm --config usr_config/4090-single.yaml --json
```

60초 동안 기록해 요약하거나 다시 볼 수도 있습니다. `record`는 기존 파일 끝에 데이터를 추가합니다.

```bash
mkdir -p captures
gputaskman-vllm record --config usr_config/4090-single.yaml --duration 60 -o captures/run.jsonl
gputaskman-vllm summary captures/run.jsonl
gputaskman-vllm replay captures/run.jsonl
```

## 문제 해결

| 증상 | 확인할 사항 |
| --- | --- |
| KV 캐시는 보이는데 가중치가 `N/A` | `docker ps`의 이름을 YAML과 대조합니다. 아래 명령으로 시작 로그를 읽을 수 있는지 확인하세요. |
| `[signature]`만 표시됨 | API와 연결할 프로세스를 특정하지 못했습니다. YAML로 서버를 지정하고 모델 이름이 있는 행을 선택하세요. |
| `Process VRAM`이 `N/A` | PID가 확인되지 않은 상태입니다. 호스트에서 소유 관계를 확인한 경우에만 `match_pid`를 지정하세요. 재시작하면 PID가 바뀔 수 있습니다. |
| `Activation Peak`가 `N/A` | 시작 로그에 해당 값이 있는지 확인하세요. vLLM 버전에 따라 서버를 시작할 때 `VLLM_LOGGING_LEVEL=DEBUG`가 필요합니다. |
| 모델명은 보이는데 캐시 사용률이 `N/A` | 해당 서버가 `/metrics`에 캐시 지표를 제공하는지 확인하세요. |

```bash
docker logs --tail 100 muse036-trial
curl -fsS http://127.0.0.1:8902/v1/models
curl -fsS http://127.0.0.1:8902/metrics | grep -E 'kv_cache_usage_perc|cache_config_info'
```

## 업데이트와 개발

`uv tool install`로 설치했다면 다음 명령으로 업데이트합니다.

```bash
uv tool upgrade gputaskman-vllm
```

소스 저장소에서 단위 테스트와 오프라인 자체 검사를 실행할 수 있습니다.

```bash
uv run --locked python -B -m unittest discover -s tests -q
uv run --locked python -B tools/live_e2e_vllm.py --self-check
```

## 원본 프로젝트와 라이선스

[gputaskman](https://github.com/shanselman/gputaskman)의 v0.9.0 기반 커밋 `f098950`에서 vLLM 메모리 분석, 서버별 YAML 설정, 화면 배치를 확장한 포크입니다. 버전은 원본 버전 뒤에 `+vllm.<major>.<minor>.<patch>`를 붙입니다. 현재 버전은 `0.9.0+vllm.0.1.0`입니다.

[플랫폼별 기능과 명령](docs/UPSTREAM_README.md) · [측정 방식과 한계](docs/DEEP-DIVE.md) · [MIT License](LICENSE) © 2026 Scott Hanselman
