# seed_006 증강 작업 코드

`parallel_campaign`은 공식 Isaac Lab Mimic 기반 스펀지 파지 시연을 물리 실행으로 수집하고 GR00T LeRobot v2 데이터로 변환한다. 두 번째 수집 라운드는 `train_c_r2`~`train_f_r2`에서 각 45개, 총 180개 합격 시연을 목표로 한다. 네 장면의 챔버·트레이 위치를 유지하면서 스펀지 자세와 도킹 명령을 독립된 Latin hypercube 표본으로 바꾼다. 원본 합격 시연은 변환 및 Hugging Face 백업 검증 후에만 정리한다.

`linked-improvement`는 기존 부품 추출부터 트레이 배치까지 중간 리셋 없이 연결 실행하는 진단 코드다. 팔 수납, 운반, 도킹 보정, 정지 후 차체 밀림을 각각 기록한다. 현재 도킹 목표 검사를 포함한 모든 품질 검사를 유지하며, 실패 후보를 합격 데이터로 포함하지 않는다.

실행 서버에는 `/workspace/hero` 아래에 공식 대회 구현, seed_006, Python 환경이 있어야 한다. 코드와 장면 파일의 복원에는 이 저장소의 `recovery` 절차와 Hugging Face의 `HYHero/ecm2027-seed13` 증강 브랜치를 사용한다. 개인 인증 정보는 GPU 서버에 복사하지 않는다.

GR00T N1.7 미세조정에는 공개 체크포인트 외에 gated 모델 `nvidia/Cosmos-Reason2-2B`에 대한 Hugging Face 계정 접근 승인이 필요하다. 이 저장소에는 모델 가중치와 토큰을 저장하지 않는다.

## 2026-12-16 진행 기록

- 스펀지 2차 수집은 네 장면에서 각 45개 합격본을 목표로 분리된 서버 작업으로 실행 중이다. 각 장면에서 조건 표본은 1차와 다른 난수 시드를 사용한다. 수집과 LeRobot v2 변환은 서버의 tmux에서 계속되고, 디스크 여유가 18GiB 아래로 떨어지면 새 시연 생성은 대기한다.
- 1차 학습용 120개, 검증용 8개는 공식 GR00T 로더로 확인했다. 2차 수집 중 학습 형식 변환은 계속된다. 실제 미세조정 시험은 Cosmos 백본 파일 접근이 HTTP 403으로 거부되어 모델 초기화 이전에 멈췄다.
- 추출→트레이 연결에서는 팔을 8cm 또는 20cm 몸쪽으로 옮긴 뒤 파지가 유지됐다. 여러 후보에서 트레이 배치와 물리 품질 검사는 통과했으나, 정지 대기 중 차체가 3~6mm 밀려 도킹 목표 검사를 통과하지 못했다. 저속 최종 접근도 이 현상을 없애지 못했다. 이 후보는 합격 데이터로 사용하지 않는다.
- 로컬 인증을 사용하는 백업 작업은 Hugging Face의 공개 증강 브랜치로 파일을 올려 크기와 SHA를 대조한 뒤에만 서버 원본을 정리한다. 이 작업은 노트북이 켜져 있어야 실행된다.

## 참고 구현과 논문

- [MimicGen](https://mimicgen.github.io/): 소수의 시연에서 물체 기준 궤적을 새 배치로 변환하는 기본 아이디어. 실제 궤적 생성에는 [Isaac Lab Mimic 공식 구현](https://github.com/isaac-sim/IsaacLab/tree/main/source/isaaclab_mimic)을 사용한다.
- [SkillGen 논문](https://arxiv.org/abs/2410.18907)과 [Isaac Lab 구현 문서](https://isaac-sim.github.io/IsaacLab/v2.3.0/source/overview/imitation-learning/skillgen.html): 물체 간 자유 공간 연결 경로를 다시 계획하는 접근. 현재 스펀지 파지 수집에는 적용하지 않았으며, 팔 회수와 구간 연결에 적용 가능성을 검토 중이다.
- [Isaac GR00T](https://github.com/NVIDIA/Isaac-GR00T): 세 카메라와 로봇 상태를 사용하는 서브태스크 정책의 미세조정 기준 구현. 현재 LeRobot v2 데이터 변환·로더 검증까지 완료했고 모델 학습은 gated 백본 승인 전에는 시작할 수 없다.
