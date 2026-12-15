# ECM 2027 seed_006

공식 로컬 시뮬레이터에서 중간 초기화 없이 13/13을 달성했습니다. 소요 시간은 324.28초이고, 50 Hz로 행동 16,214개를 기록했습니다. 베이스 이동 후 조작 시작까지의 최소 정지 구간은 1.52초였습니다. 조작 중 자유 베이스의 최대 수평 변위는 53.576 mm였습니다.

공식 손목 카메라의 영상면에서 수직 방향을 판별할 수 있는 프레임을 기준으로, 화면이 90° 이상 뒤집힌 시간은 seed_005의 160.2초에서 153.52초로 줄었습니다. 오른팔 관절 하나 이상이 가동 한계의 5° 이내에 있었던 시간은 155.6초에서 145.24초로 바뀌었습니다. 구간별 자세는 posture_comparison.json, 챔버 접촉력은 clearance.json에 기록했습니다.

[학습 데이터와 손목 카메라 비교 영상](https://huggingface.co/datasets/HYHero/ecm2027-seed13/tree/d359870b05f0127ee075eb4034a5fa78df4324ad) · [검증 결과](verification.json) · [복원용 아카이브](https://github.com/YWhero/sgeai_1213/releases/tag/hero-workspace-seed-006)

새 서버에 준비한 세팅 저장소에서 `python3.12 recovery/seed006.py work`를 실행하면 수집 코드, 중간 상태와 로그를 복원합니다. 검증된 학습 묶음은 `python3.12 recovery/seed006.py seed`로 받습니다. 특정 실행의 원본 HDF5는 실행 이름을 지정해 `python3.12 recovery/seed006.py attempt trial03`으로 복원할 수 있습니다. [공식 환경과 고정 버전 복원 방법](../../recovery/README.ko.md)
