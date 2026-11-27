"""시뮬레이터 정보(물체 위치·형상)를 쓰는 스크립트 파지 후보. 학습 데이터에서 성공 후보를 확보하는 용도로만 사용(실제 복구에는 미사용).
파지 목표 계산은 jungbeom 의 Planner(scripts/exp_libero_loop_v2c.py, libero_specs_v2c.auto_spec)를 읽기 전용 import 로 재사용.
행동 = OSC delta 서보: 위치 clip(3·err/0.05), 손 yaw 를 목표 ydir 로 P 제어(그리퍼 대칭이라 ±ydir 중 가까운 쪽), 그리퍼는 계획 단계에 따름."""
import sys, importlib.util
import numpy as np
JB = "/home/nuri/바탕화면/jungbeom"
_spec = importlib.util.spec_from_file_location("jb_loop_v2c", f"{JB}/scripts/exp_libero_loop_v2c.py"); _m = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_m)
Planner = _m.Planner
from fasi.vla.libero_specs_v2c import auto_spec
YAW_SIGN = 1.0

def yaw_err(task, ydir):
    if ydir is None: return 0.0
    y = task.eef_R()[:, 1]; best = None
    for d in (ydir, -ydir):
        e = float(np.arctan2(y[0] * d[1] - y[1] * d[0], y[0] * d[0] + y[1] * d[1]))
        if best is None or abs(e) < abs(best): best = e
    return best

class Scripted:
    def __init__(self, task, obj=None):
        self.t = task; spec = [g for g in auto_spec(task) if g.get("kind") == "pick_place"]
        if obj is not None: spec = [g for g in spec if g["obj"] == obj] or spec
        self.ok = len(spec) > 0; self.g = spec[0] if spec else None; self.pl = Planner(task, spec) if spec else None; self.closing_steps = 0
    def action(self):
        pl = self.pl.plan(0, self.g); eef = self.t.eef(); a = np.zeros(7)
        a[:3] = np.clip(3.0 * (pl["target"] - eef) / 0.05, -1, 1)
        a[5] = np.clip(YAW_SIGN * 2.0 * yaw_err(self.t, pl.get("ydir")) / 0.5, -1, 1)
        gr = pl["grip"]
        if gr in ("hold", "closed"): a[6] = 1.0
        elif gr == "open": a[6] = -1.0
        else: a[6] = 1.0 if np.linalg.norm(eef - pl["target"]) < pl.get("thr", 0.012) else -1.0
        return a, pl["phase"]
    def holding(self): return self.pl.holding(self.g["obj"])

class Scripted2:
    """Planner 에서 잡을 지점(grasp)·손 방향(ydir)만 얻고, 동작은 단순 상태기계: hover(물체 위 10cm, 열림) -> descend(잡을 지점) -> close(15스텝) -> lift(10cm, 닫힘)."""
    def __init__(self, task, obj=None):
        self.t = task; spec = [g for g in auto_spec(task) if g.get("kind") == "pick_place"]
        if obj is not None: spec = [g for g in spec if g["obj"] == obj] or spec
        self.ok = len(spec) > 0; self.g = spec[0] if spec else None; self.pl = Planner(task, spec) if spec else None
        self.phase = "hover"; self.n = 0; self.grasp = None; self.ydir = None
        if self.ok: self._target()
    def _target(self):
        self.pl.ep = {0: {"descend": True}}
        out = self.pl.plan(0, self.g); self.grasp = np.asarray(out["target"], float); self.ydir = out.get("ydir")
    def action(self):
        t = self.t; eef = t.eef(); a = np.zeros(7); self.n += 1
        if self.phase == "hover":
            self._target(); tgt = self.grasp + np.array([0, 0, 0.10]); a[6] = -1.0
            if np.linalg.norm(eef[:2] - tgt[:2]) < 0.01 and abs(eef[2] - tgt[2]) < 0.02 and abs(yaw_err(t, self.ydir)) < np.radians(8): self.phase, self.n = "descend", 0
        elif self.phase == "descend":
            tgt = self.grasp; a[6] = -1.0
            if np.linalg.norm(eef - tgt) < 0.01 or self.n > 40: self.phase, self.n = "close", 0
        elif self.phase == "close":
            tgt = self.grasp; a[6] = 1.0
            if self.n >= 15: self.phase, self.n = "lift", 0
        else:
            tgt = self.grasp + np.array([0, 0, 0.10]); a[6] = 1.0
        a[:3] = np.clip(3.0 * (tgt - eef) / 0.05, -1, 1)
        if self.phase in ("hover", "descend"): a[5] = np.clip(2.0 * yaw_err(t, self.ydir) / 0.5, -1, 1)
        return a, self.phase
    def done(self): return self.phase == "lift" and self.n >= 15
    def holding(self): return self.pl.holding(self.g["obj"])

class Scripted3(Scripted2):
    """Scripted2 변형: 물체 위 높이(hover), 위치 이득(gain), 잡을 지점 수평 오프셋(off, 로봇 기준 x·y m) 을 바꾼 다른 성공 경로 후보."""
    def __init__(self, task, hover=0.10, gain=3.0, off=(0.0, 0.0), obj=None):
        self.hv, self.gain, self.off = hover, gain, np.array([off[0], off[1], 0.0]); super().__init__(task, obj)
    def _target(self):
        super()._target(); self.grasp = self.grasp + self.off
    def action(self):
        t = self.t; eef = t.eef(); a = np.zeros(7); self.n += 1
        if self.phase == "hover":
            self._target(); tgt = self.grasp + np.array([0, 0, self.hv]); a[6] = -1.0
            if np.linalg.norm(eef[:2] - tgt[:2]) < 0.01 and abs(eef[2] - tgt[2]) < 0.02 and abs(yaw_err(t, self.ydir)) < np.radians(8): self.phase, self.n = "descend", 0
        elif self.phase == "descend":
            tgt = self.grasp; a[6] = -1.0
            if np.linalg.norm(eef - tgt) < 0.01 or self.n > 40: self.phase, self.n = "close", 0
        elif self.phase == "close":
            tgt = self.grasp; a[6] = 1.0
            if self.n >= 15: self.phase, self.n = "lift", 0
        else:
            tgt = self.grasp + np.array([0, 0, 0.10]); a[6] = 1.0
        a[:3] = np.clip(self.gain * (tgt - eef) / 0.05, -1, 1)
        if self.phase in ("hover", "descend"): a[5] = np.clip(2.0 * yaw_err(t, self.ydir) / 0.5, -1, 1)
        return a, self.phase
