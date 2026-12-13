# 2026-12-13 서버 복원

공개 Release `hero-workspace-2026-12-13`의 `history`에는 이전 시연, 중간 HDF5, 제어 코드와 작업 로그가 있다. `latest`에는 이번 수집, 평가, 시연, 설치 버전 기록이 있다. 마지막 도킹 비교와 최종 선택 결과는 마지막 계층인 `finish`에 있다. 대용량 데이터의 블록 위치와 SHA-256은 각 계층의 manifest에 있다. 복원 도구는 GitHub의 자산 해시와 압축을 푼 파일의 해시를 모두 확인한다.

## 새 서버에서 실행

최종 학습 데이터만 필요하면 공개 Hugging Face 데이터셋에서 검증된 `seed_004`(8.10GB)를 바로 내려받을 수 있다. 전체 작업 이력과 실행 환경을 복원하려면 아래 절차를 따른다. [시드 파일과 SHA-256 목록](https://huggingface.co/datasets/HYHero/ecm2027-seed13/tree/2295cbe40d85c39002a7b55d6c6eab0dc03a9c8d)

Linux x86_64, Python 3.12, RTX GPU, 호환 NVIDIA 드라이버가 필요하다. 수집에 사용한 장비는 Ubuntu 24.04와 RTX 5090 32 GB였다. 절대 경로가 기록된 기존 도구는 `/workspace/hero`를 사용한다. 아래 예에서는 다운로드 캐시까지 같은 작업 디스크에 둔다. 전체 이력을 복원할 때는 캐시, HDF5, 재설치된 환경을 함께 담을 여유 공간을 확보한다.

```bash
mkdir -p /workspace/hero
git clone https://github.com/YWhero/sgeai_1213.git /workspace/hero/.restore-tools
python3 /workspace/hero/.restore-tools/recovery/restore.py \
  --root /workspace/hero --cache /workspace/hero/.restore-cache \
  --layers history latest finish
bash /workspace/hero/.restore-tools/recovery/restore_runtime.sh
```

호스트에는 `git-lfs`, `ffmpeg`, `libzstd1`, `python3.12-venv`, `curl`이 필요하다. 각 공개 배포처의 이용 조건에 따라 다운로드한다. 원본 Batch 1은 사용한 에피소드 한 개만 가져온다. 설치 기록과 참조 파일 해시는 `seed_full/complete13/environment`에 있다. 원래 작업의 소켓과 접속 암호는 새 서버에서 생성한다.

수집한 시드를 확인하려면 복원된 `seed_full/complete13` 아래의 검증 디렉터리에서 `verification.json`과 `demo.mp4`를 연다. 학습 인덱스와 데이터 증강 예제는 같은 디렉터리의 `README.md`에 설명돼 있다.

공개 파일 목록에서 빠진 항목과 이유는 manifest의 `excluded` 레코드에 기록돼 있다. 설치된 서드파티 바이너리, 패키지 캐시, 원본 데이터와 가중치는 설치 스크립트가 공식 배포처에서 받는다. 개인용 전체 복원 볼륨은 원서버의 `/workspace/hero/replica_20261213`에 있다. 공개 백업을 이용할 때는 GitHub와 Hugging Face 계정 로그인이 필요하지 않다.
