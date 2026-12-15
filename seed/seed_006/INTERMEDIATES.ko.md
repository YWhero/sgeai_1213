# 중간 검증 단계 복원

`python3.12 recovery/seed006.py work`는 수집 코드와 로그를 복원하고, `intermediate_stages.zip`에서 `stage_trial12`와 `stage_trial15`의 중간 HDF5, 증강 데이터, 구간 인덱스, 품질 검증표를 복원합니다. 압축 파일에 포함된 파일 30개는 각각 SHA-256으로 검증합니다.

`stage_trial15/demo.h5`와 `stage_trial15/demo.mp4`는 원본 시연과 같은 파일을 참조합니다. `python3.12 recovery/seed006.py attempt trial15`를 실행하면 원본 HDF5를 받고 해당 경로를 연결합니다. `stage_trial12/demo.h5`에서 원본 카메라를 읽으려면 `python3.12 recovery/seed006.py attempt trial12`로 당시 원본도 복원합니다.

최종 학습 시연은 `python3.12 recovery/seed006.py seed`로 받습니다. 복원 경로는 `/workspace/hero/seed_full/validated/seed_006`입니다.
