# RTX 5090 수집 서버 인계

역할 B의 고정 소스는 팀 저장소 `613a335`, 공식 환경 `9759226`, Isaac Lab `28a37ce`, Isaac Sim 6.0.1이다. 원본 seed는 HF `d359870`, 기준 사례는 `936e9f0`이다. [기준 자료 SHA-256](verified.json) · [캠페인 공개 경로](https://huggingface.co/datasets/HYHero/ecm2027-seed13/tree/augmentation-seed-006/augmentation/seed006/campaign1220)

| 스킬 | 인계 당시 적격 원본 | 추가 목표 | 첫 시험 |
|---|---:|---:|---|
| 왼쪽→뒤→오른쪽 세 벽 | 6 | 99 | train_d, 31204 보정, 오른손 추가 후퇴 0 mm. 두 번 재현 |
| 바닥 | 65 | 40 | nominal, reverse3 3 mm 역방향 획 재현 |
| 스펀지 내려놓기 | 79 | 26 | 직전 앞벽 닦기를 물리에서 실행한 뒤 같은 파지로 도킹·배치 |

최종 목표는 스킬별 고유 학습 원본 100개와 계보가 겹치지 않는 검증 원본 5개다. 기준 재현, 같은 시연에서 자른 여러 클립, 카메라별 영상은 수량에 더하지 않는다. 첫 실행 큐는 재현과 작은 파일럿까지다. 이후 초기조건·기존 manifest 중복을 대조해 다음 큐를 정한다.

## 복원 및 실행

승인된 이 인스턴스의 루트는 `/workspace/hero`이며 로컬 overlay다. 인스턴스 삭제 전에 원격 업로드 영수증을 대조한다. 모든 명령은 이 루트에서 실행한다. 새 서버에 Python 3.12, Git LFS, FFmpeg/ffprobe, NVIDIA RTX와 헤드리스 Vulkan 런타임이 필요하다.

1. 현재 GitHub 소스에서 이 디렉터리를 `campaign1220/dec20`으로 복사하고, 고정 팀 커밋을 별도로 `.restore-tools`에 체크아웃한다. 고정 커밋의 `env.sh`를 루트로 복사한다. `mkdir -p logs migration campaign1220/reference` 후 `bash campaign1220/dec20/setup.sh`를 실행한다. 기존 런타임 복원이 완료된 곳은 `migration/base.ready`와 seed 해시를 확인한다.
2. `python3.12 -m venv tools/qa`로 보조 환경을 만들고 h5py, numpy, scipy, pandas, pyarrow, huggingface_hub를 설치한다. `tools/qa/bin/python campaign1220/dec20/fetch.py`로 세 벽 원본·연결 trace·판정 및 바닥 원본·판정을 확인한다.
3. `nohup python3 -u campaign1220/dec20/run.py >logs/c1220queue.log 2>&1 </dev/null &`로 실행한다. 작업자 하나가 공식 PhysX CPU·RTX 카메라 3대·seed 42로 순차 실행한다. 원격 셸이 닫혀도 큐는 독립적으로 동작한다. 각 시도의 실행 상태는 `campaign1220/jobs.json`, 시뮬레이터 로그는 `logs/c1220*.log`, 세 벽과 내려놓기 판정은 `augmentation/seed006_pilot/diverse_campaign/raw/*_c1220*/case_*.json`, 바닥 판정은 `campaign1220/floor`에 남는다. job finished는 실행 종료다. 시연 합격은 개별 판정에서 확인한다.
4. `tools/qa/bin/python campaign1220/dec20/pack.py`로 완료된 케이스만 다시 읽는다. 파일럿 합격본에서만 50 Hz·19D 원본을 LeRobot 16D 상태·14D 행동·세 영상으로 변환한다. 예측 지평은 24스텝이다. 각 tar에 판정·원본 SHA-256·변환 해시를 넣고 `campaign1220/delivery`에 기록한다. 파일럿의 train 디렉터리는 후보이며 실제 학습·검증 배정은 계보 중복 대조 후 확정한다.

세 벽은 면별 동일 연속 접촉 125스텝과 접선 폭 20 mm, 각 면의 차체·파지·비활성 팔 기준과 두 전환의 연속성을 함께 검사한다. 바닥은 접촉·폭 외에 직전 행동 정렬과 전체 RGB의 재개봉 검사를 수행한다. 내려놓기는 이전 닦기, 파지 유지, 목표 위치·높이, 해제 후 안정성 및 손 회수를 검사한다. 결과물에는 실제 성공 여부를 기록한다. 독립 실패는 이후 스킬의 첫 파일럿을 막지 않는다.
