"""방전 시작 후 300~600초 구간의 전압 강하로 SOH를 예측하는 GP. 예측 구간을 함께 반환."""
import sys

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler

# 방전시간은 정전류 조건에서 용량과 같은 정보라 입력에서 제외
FEATURES = ["구간전압강하"]
BASELINE_FEATURES = ["초기전압강하", "초기평균전압", "초기온도상승"]


class SOHModel:
    def __init__(self, features=FEATURES, cell_variance=True):
        self.features = list(features)
        self.cell_variance = cell_variance
        self.tau2 = 0.0

    def _fit_gp(self, df):
        kernel = (ConstantKernel(1.0) * Matern(length_scale=np.ones(len(self.features)), nu=2.5)
                  + WhiteKernel(1e-3))
        scaler = StandardScaler().fit(df[self.features].to_numpy())
        gp = GaussianProcessRegressor(kernel, normalize_y=True, n_restarts_optimizer=2,
                                      random_state=0)
        gp.fit(scaler.transform(df[self.features].to_numpy()), df["SOH"].to_numpy())
        return scaler, gp

    def _predict_gp(self, fitted, df):
        scaler, gp = fitted
        return gp.predict(scaler.transform(df[self.features].to_numpy()), return_std=True)

    def _estimate_cell_variance(self, df):
        """GP는 셀 간 오프셋을 모르므로 구간이 좁게 나온다.
        학습 셀을 하나씩 빼고 예측한 잔차에서 GP 분산을 넘는 몫을 셀 간 분산으로 본다."""
        cells = df["배터리"].unique()
        if len(cells) < 3:
            return 0.0
        resid2, var = [], []
        for c in cells:
            inner, held = df[df["배터리"] != c], df[df["배터리"] == c]
            mean, std = self._predict_gp(self._fit_gp(inner), held)
            resid2.append((mean - held["SOH"].to_numpy()) ** 2)
            var.append(std ** 2)
        return max(0.0, float(np.mean(np.concatenate(resid2)) - np.mean(np.concatenate(var))))

    def fit(self, df):
        self.fitted = self._fit_gp(df)
        self.tau2 = self._estimate_cell_variance(df) if self.cell_variance else 0.0
        return self

    def predict(self, df):
        mean, std = self._predict_gp(self.fitted, df)
        return mean, np.sqrt(std ** 2 + self.tau2)


def fit_leave_one_battery_out(df, holdout, **kwargs):
    """배터리 단위 분할. 같은 배터리의 사이클이 학습과 검증에 섞이면 성능이 과대평가됨."""
    train, test = df[df["배터리"] != holdout], df[df["배터리"] == holdout]
    model = SOHModel(**kwargs).fit(train)
    mean, std = model.predict(test)
    y = test["SOH"].to_numpy()
    return model, {
        "holdout": holdout,
        "rmse": float(np.sqrt(np.mean((mean - y) ** 2))),
        "coverage95": float(np.mean(np.abs(mean - y) <= 1.96 * std)),
        "halfwidth95": float(np.mean(1.96 * std)),
    }


def compare(df):
    configs = {
        "기준(초기 300초 특성 3개)": dict(features=BASELINE_FEATURES, cell_variance=False),
        "구간전압강하": dict(features=FEATURES, cell_variance=False),
        "구간전압강하+셀간분산": dict(features=FEATURES, cell_variance=True),
    }
    for name, kw in configs.items():
        rows = [fit_leave_one_battery_out(df, b, **kw)[1] for b in sorted(df["배터리"].unique())]
        print(f"\n[{name}]")
        for r in rows:
            print(f"  {r['holdout']}  RMSE {r['rmse']:.3f}  포함률 {r['coverage95']:.2f}  "
                  f"구간 반폭 {r['halfwidth95']:.3f}")
        print(f"  평균  RMSE {np.mean([r['rmse'] for r in rows]):.3f}  "
              f"포함률 {np.mean([r['coverage95'] for r in rows]):.2f}")


if __name__ == "__main__":
    import warnings

    from .data import read_cycles
    warnings.filterwarnings("ignore")
    compare(read_cycles(sys.argv[1] if len(sys.argv) > 1 else "data/cycles.duckdb"))
