# snapshot/restore 불일치 원인 (restore_diag.py, restore_diag2.py, restore_fix.py)

정책 추론 없이 저장된 실행 행동만 넣어 비교. libero_env.py 는 읽기만 함.

## 원인 (확인)
- 물리 상태(qpos, qvel)는 기존 restore 뒤에도 끝까지(60 스텝) 비트 단위로 같다.
- 다른 것은 robosuite 관측기(Observable)의 내부 샘플링 상태: _time_since_last_sample(0.002 s = 하위스텝 1개 어긋남), _current_delay, _current_observed_value, _sampled.
  snapshot 에 없고, restore 의 regenerate_obs_from_state 가 관측기를 강제 갱신하며 바꾼다. 이후 관측(영상·손 위치)이 다른 하위스텝에서 샘플된다.
- 그래서 복원 직후 관측 영상이 원래와 최대 120(픽셀값) 다르고, 손 위치 관측이 0.1~1 mm 어긋난다. 정책 입력이 달라져 닫힌 루프에서 2.8 cm 로 벌어졌다.
- 두 번 복원한 결과가 서로 다른 이유: 관측기 상태가 직전 실행이 끝난 상태로 남는다.
- data.ctrl 도 복원되지 않지만 매 하위스텝 전에 컨트롤러가 덮어써서 물리에는 영향 없음.

## 수정안 (restore_fix.py 의 snapshot2/restore2; 기존 파일 불변)
snapshot 에 모든 관측기의 내부 상태 4개와 data.ctrl 을 더하고, restore 뒤 그것을 되돌리며 task.obs 를 snapshot 시점 관측으로 둔다.

| 상태 | 경로 | 첫 불일치 | 관측 최대 차 | 물리 최대 차 | 저장 eef 와 차 |
|---|---|---|---|---|---|
| goal/t0 i21 t=240 | 기존 restore ×2 | 241 | 148~196 | 0 | 0.49~0.98 mm |
| | 수정 restore ×3 | 없음 | 0 | 0 | 5.9e-08 m |
| 10/t0 i29 t=50 | 기존 restore ×2 | 51 | 101~117 | 0 | 0.14~0.27 mm |
| | 수정 restore ×3 | 없음 | 0 | 0 | 2.9e-08 m |
수정 restore 3회끼리도 관측(영상 포함)·물리 모두 차이 0.

## 남은 확인
- 정책을 넣은 닫힌 루프 재현(후보 0 분기가 저장 궤적과 1 mm 이내)은 파일럿 재개 시 검증 단계에서 확인해야 한다.
