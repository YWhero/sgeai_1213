# ECM 2027 챔버 정비 — 시뮬레이션, 정책 평가 및 seed_006 증강

**RTX 5090 수집 서버**는 [12월 20일 수집·인계 절차](recovery/dec20/README.ko.md)를 사용한다. 세 벽 연속 닦기, 바닥 닦기, 스펀지 내려놓기를 담당한다. 학습 서버의 스냅샷과 큐는 독립적으로 운영한다.

**새 서버에서는 [단일 서버 재개 안내](augmentation-seed006/RESUME_2026-12-17.ko.md)부터 읽는다.** 대회 공식 6단계·13점과 팀의 조작 스킬 11개 대응표, 마감·제출 규칙, 설치·추론 명령, gRPC 관측·행동, Docker 평가 절차와 최신 증강 우선순위를 한곳에 정리했다.

| 하려는 일 | 시작 위치 | 확인할 결과 |
|---|---|---|
| 공식 환경과 공개 ACT 재현 | 이 README의 설치·ACT 실행 절, install.sh와 run_act.sh | 첫 Step부터 에피소드 종료까지의 로그와 score.json |
| 우리 정책의 제출 준비 | 재개 안내의 ‘우리 정책을 평가기에 연결하는 법’ | 오프라인 팀 이미지, 환경별 리셋, 로컬 전체 점수표 |
| 증강 이어가기 | 재개 안내 2~6절과 고정 HF 백업 | 시연·판정·해시 대조 후 저수량 스킬의 새 케이스 |

공식 평가에서 정책은 평가기가 제공한 gRPC 주소에 접속한다. 시뮬레이터가 있는 호스트와 팀의 정책 이미지는 별도 실행 환경이다. 이 저장소의 13/13 기록은 기준 시연 성적이다. 팀 통합 정책의 20회 점수는 별도 평가가 필요하다. [대회 규정](https://nrp.gov.sg/SGEAIchallenge/challenge/)

[12월 16일 A/B 서버 복원본 및 당시 학습 기록](recovery/dec16/README.ko.md)

[오른팔 자세를 수정한 13/13 시연과 복원 방법](seed/seed_006/README.ko.md)

## 12월 14일 수정 시연

`seed_005`는 오른손의 뚜껑 손잡이 이탈, 개방 후 오른팔 후퇴, 앞벽 도킹 전 왼팔 수납을 수정한 연속 시연입니다. 공식 로컬 평가기에서 13/13을 기록했습니다. 세 구간의 접촉 측정값과 재수집 방법을 함께 제공합니다. [수정 시연 및 재현 파일](seed/seed_005/README.ko.md)

## 12월 13일 작업 복원

[최종 시드의 소스·학습 구간·검증 로그](seed/)와 [시연 영상](https://github.com/YWhero/sgeai_1213/releases/download/hero-workspace-2026-12-13/finish-preview.mp4)을 확인할 수 있습니다. 최종 연속 시연은 공식 로컬 평가기에서 13/13을 기록했습니다. 13,205스텝 동안 BASE와 MANIP 명령을 분리했고, 도킹 후 정지 구간은 최소 1.52초였습니다.

시연 제어기, 중간 HDF5, 평가 로그, 학습용 시드, 설치 환경을 같은 저장소의 분할 Release 자산으로 보관합니다. 새 서버에서의 복원 명령과 검증 방식은 [서버 복원 안내](recovery/README.ko.md)에 있습니다.

학습에 사용할 `seed_004`는 Hugging Face에서 받을 수 있습니다. 검증된 버전에는 연속 시연, 11개 조작 구간, 데이터 증강용 좌표와 수집 코드 등 23개 파일(8.10GB)이 포함되어 있습니다. 파일별 SHA-256은 `SHA256SUMS`에 있습니다. [검증된 시드 다운로드](https://huggingface.co/datasets/HYHero/ecm2027-seed13/tree/2295cbe40d85c39002a7b55d6c6eab0dc03a9c8d)

공식 Chamber Service 시뮬레이터에서 공개 ACT checkpoint-40000을 실행한다. 테스트에 사용한 호스트는 Ubuntu 24.04 x86_64, Python 3.12, RTX 5090 32 GB, NVIDIA 드라이버 580.178.04다. CPU 물리, 단일 환경, 공식 예제 시드 42를 사용한다.

## 새 서버로 전송

로컬 PC에서 이 저장소를 체크아웃한다. 아래 PowerShell 명령은 커밋된 파일만 묶어 보낸다. 서버에는 개인 GitHub 계정, 저장소 origin, Git 이력, 토큰, SSH 개인키를 복사할 필요가 없다. SSH 인증에 필요한 서버 측 공개키와 호스팅 사업자의 접속 로그는 별도로 관리된다.

```powershell
$server = 'YOUR_SSH_ALIAS'
git archive --format=tar.gz -o setup.tar.gz HEAD
ssh -a $server 'umask 077 && mkdir -p /workspace/hero'
scp -o ForwardAgent=no setup.tar.gz "${server}:/workspace/hero/setup.tar.gz"
ssh -a $server 'cd /workspace/hero && tar -xzf setup.tar.gz'
```

새 서버의 빈 /workspace/hero 디렉터리를 사용한다. 호스트에 git, git-lfs, curl, python3.12-venv, ffmpeg, iproute2, NVIDIA Vulkan 드라이버와 X11 런타임이 필요하다. 외부 시점 녹화 모드에는 Xvfb, xauth, xkbcomp가 설치된 Ubuntu 이미지를 사용한다. 기존 서버에서는 X11 도구를 작업공간 내부에 별도로 설치했다.

## 설치와 원본 샘플 열람

```bash
cd /workspace/hero
bash install.sh
```

시뮬레이터와 모델, 데이터는 고정된 공식 리비전에서 공개 URL로 내려받는다. 데이터는 Batch 1 원본 한 에피소드(압축 해제 후 약 2.8 GiB)다. 설치가 끝나면 Batch1.html에서 첫 프레임을 확인할 수 있다. Batch1.ipynb의 frame을 바꾸면 다른 시점을 볼 수 있다.

## ACT 실행

NVIDIA Isaac Sim 사용 조건을 확인하고 동의한 뒤 실행한다. 다음 두 모드 중 하나를 선택한다.

```bash
cd /workspace/hero
bash run_act.sh
```

공식 평가기가 results/ 아래에 카메라 세 대의 MP4, 행동 이벤트와 에피소드 기록을 작성한다. 완료된 에피소드의 manifest.json 및 score.json을 확인한다. 최대 45,000스텝으로 실제 소요 시간은 호스트에 따라 달라진다.

```bash
cd /workspace/hero
bash run_gui.sh
```

두 번째 모드는 서버 가상 디스플레이에서 Isaac Sim을 실행하고 뷰포트를 simulator-view.mp4에 추가로 녹화한다. 화면 녹화는 1440×900 가상 디스플레이에서 검증했던 고정 크롭을 사용하므로 Kit 창 배치에 따라 구도가 달라질 수 있다. 브라우저 연결은 필요하지 않다.

공식 시뮬레이터 커밋은 9759226b84e46bb157df43878368c5a8b226f6b5이다. 정책 어댑터는 로컬 구현이며 공식 gRPC 인터페이스와 체크포인트 정규화 통계를 사용한다. 세 카메라를 224×224로 맞추고 77차원 상대 관절 위치를 입력해 legacy 20차원 행동을 출력한다. 설치 스크립트는 공식 버전 제약을 사용하며 모든 간접 의존성을 고정한 컨테이너 이미지는 제공하지 않는다.

[시뮬레이터](https://github.com/rocochallenge/ecm2027_sim_track) · [ACT 체크포인트](https://huggingface.co/sgeaichallenge/ecm27_sim_track) · [데이터](https://huggingface.co/datasets/sgeaichallenge/ecm2027_sim_data)
