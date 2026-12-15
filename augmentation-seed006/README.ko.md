# seed_006 증강 작업 코드

`parallel_campaign`은 공식 Isaac Lab Mimic 기반 스펀지 파지 시연을 물리 실행으로 수집하고 GR00T LeRobot v2 데이터로 변환한다. 두 번째 수집 라운드는 `train_c_r2`~`train_f_r2`에서 각 45개, 총 180개 합격 시연을 목표로 한다. 네 장면의 챔버·트레이 위치를 유지하면서 스펀지 자세와 도킹 명령을 독립된 Latin hypercube 표본으로 바꾼다. 원본 합격 시연은 변환 및 Hugging Face 백업 검증 후에만 정리한다.

`linked-improvement`는 기존 부품 추출부터 트레이 배치까지 중간 리셋 없이 연결 실행하는 진단 코드다. 팔 수납, 운반, 도킹 보정, 정지 후 차체 밀림을 각각 기록한다. 현재 도킹 목표 검사를 포함한 모든 품질 검사를 유지하며, 실패 후보를 합격 데이터로 포함하지 않는다.

실행 서버에는 `/workspace/hero` 아래에 공식 대회 구현, seed_006, Python 환경이 있어야 한다. 코드와 장면 파일의 복원에는 이 저장소의 `recovery` 절차와 Hugging Face의 `HYHero/ecm2027-seed13` 증강 브랜치를 사용한다. 개인 인증 정보는 GPU 서버에 복사하지 않는다.

GR00T N1.7 미세조정에는 공개 체크포인트 외에 gated 모델 `nvidia/Cosmos-Reason2-2B`에 대한 Hugging Face 계정 접근 승인이 필요하다. 이 저장소에는 모델 가중치와 토큰을 저장하지 않는다.

## 참고 구현과 논문

- [MimicGen](https://mimicgen.github.io/): 소수의 시연에서 물체 기준 궤적을 새 배치로 변환하는 기본 아이디어. 실제 궤적 생성에는 [Isaac Lab Mimic 공식 구현](https://github.com/isaac-sim/IsaacLab/tree/main/source/isaaclab_mimic)을 사용한다.
- [SkillGen 논문](https://arxiv.org/abs/2410.18907)과 [Isaac Lab 구현 문서](https://isaac-sim.github.io/IsaacLab/v2.3.0/source/overview/imitation-learning/skillgen.html): 물체 간 자유 공간 연결 경로를 다시 계획하는 접근. 현재 스펀지 파지 수집에는 적용하지 않았으며, 팔 회수와 구간 연결에 적용 가능성을 검토 중이다.
- [Isaac GR00T](https://github.com/NVIDIA/Isaac-GR00T): 세 카메라와 로봇 상태를 사용하는 서브태스크 정책의 미세조정 기준 구현. 현재 LeRobot v2 데이터 변환·로더 검증까지 완료했고 모델 학습은 gated 백본 승인 전에는 시작할 수 없다.
