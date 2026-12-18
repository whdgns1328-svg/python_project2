import numpy as np
import openpyxl
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import Normalize
from scipy import stats
from scipy.interpolate import RBFInterpolator
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm


# ==============================================================================
# 0. 공통 상수 및 초기 설정
# ==============================================================================
PATH_PECVD = 'data/pjt2_eqp_paramters.xlsx'
PATH_COORD = 'data/pjt2_coordinate.xlsx'
PATH_THK = 'data/pjt2_thickness.xlsx'

FACTORS = {
    'Temp': 'rep_Temp', 'Power': 'rep_Power', 'Pressure': 'rep_Pressure',
    'Si2H6': 'rep_Si2H6', 'N2O': 'rep_N2O', 'TN2': 'rep_TN2'
}
OPT_FACTORS = list(FACTORS.values())
TRACK_TAGS = ['Si2H6', 'N2O', 'TN2', 'Pressure', 'Power', 'Temp']
TAG_UNITS = {'Si2H6': 'sccm', 'N2O': 'sccm', 'TN2': 'sccm', 'Pressure': 'mTorr', 'Power': 'W', 'Temp': '℃'}

CENTER_IDS = [2, 4, 6, 10, 13, 16]
CENTER_COL = 'Run#Center'

SPLIT_GROUPS = {
    '1, 2, 18  (Temp)': ([1, 2, 18], 'Temp'),
    '3, 4, 5  (Power)': ([3, 4, 5], 'Power'),
    '6, 7, 8  (Pressure)': ([6, 7, 8], 'Pressure'),
    '9, 10, 11  (Si2H6)': ([9, 10, 11], 'Si2H6'),
    '12, 13, 14  (N2O)': ([12, 13, 14], 'N2O'),
    '15, 16, 17  (TN2)': ([15, 16, 17], 'TN2'),
    '2, 10, 16  (동일 조건)': ([2, 10, 16], None),
}
FACTOR_NAMES = {
    'Temp': 'Temperature', 'Power': 'Power', 'Pressure': 'Pressure',
    'Si2H6': 'Si2H6', 'N2O': 'N2O', 'TN2': 'TN2'
}
REGIONS = {'Total points (49)': None, 'Center points (25)': 25}
RESPONSES = {
    'thickness (waf_mean, 49점)': ('waf_mean', 'mean', 'Å'),
    'thickness (waf_cmean, 25점)': ('waf_cmean', 'mean', 'Å'),
    'uniformity NU (%)': ('waf_mean', 'uniformity', '%')
}


def set_korean_font():
    candidates = ['Malgun Gothic', 'AppleGothic', 'NanumGothic', 'Noto Sans CJK KR', 'Noto Sans KR']
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in installed:
            plt.rcParams['font.family'] = name
            break
    plt.rcParams['axes.unicode_minus'] = False


set_korean_font()


# ==============================================================================
# 1. 데이터 로드 및 EDA (메뉴 1)
# ==============================================================================
def load_data(stepname='Depo'):
    df_all = pd.read_excel(PATH_PECVD, engine='openpyxl')
    df_pecvd = df_all[df_all['chA_VIR_Step_Name'] == stepname].copy()
    df_pecvd.dropna(axis=1, inplace=True)

    df_pecvd['chA_VIR_APC_Setpoint'] = df_pecvd['chA_VIR_APC_Setpoint'].str.split(' ').str[1].astype('int')
    df_pecvd = df_pecvd.drop(columns=[c for c in df_pecvd.columns if df_pecvd[c].nunique() <= 1])
    df_pecvd = df_pecvd.reset_index(drop=True)

    df_coor = pd.read_excel(PATH_COORD, engine='openpyxl')
    df_thk = pd.read_excel(PATH_THK, engine='openpyxl')
    df_thk.columns = [s.strip() for s in df_thk.columns]

    df_waf = pd.concat([df_coor, df_thk.iloc[:, 1:]], axis=1)
    df_recipe = setpoint_pro(df_pecvd, df_waf)
    df_recipe['WaferNo'] = df_recipe['WaferNo'].str.split('_').str[3]
    return df_pecvd, df_waf, df_recipe


def setpoint_pro(df_pecvd, df_waf):
    setpoint = [
        'chA_VIR_Recipe_Name', 'chA_AO_mfc2_setpoint_Si2H6', 'chA_AO_mfc3_setpoint_N2O',
        'chA_AO_mfc10_setpoint_TN2', 'chA_VIR_APC_Setpoint', 'USER RF SET', 'chA_VIR_Heater_Temp_Set'
    ]
    flow = [
        'chA_AI_mfc2_flow_Si2H6', 'chA_AI_mfc3_flow_N2O', 'chA_AI_mfc10_flow_TN2',
        'chA_AI_Manometer_Pressure', 'FORWARD POWER', 'chA_VIR_Heater_Temp'
    ]

    df_t = df_pecvd[setpoint + flow].copy()
    df_t.columns = [
        'WaferNo', 'rep_Si2H6', 'rep_N2O', 'rep_TN2', 'rep_Pressure', 'rep_Power', 'rep_Temp',
        'flow_Si2H6', 'flow_N2O', 'flow_TN2', 'flow_Pressure', 'flow_Power', 'flow_Temp'
    ]

    tmean_list, cmean_list, unif_list = [], [], []
    for w in df_t['WaferNo']:
        wno = str(w).split('_')[3] if '_' in str(w) else str(w)
        if 'Run#' + wno in df_waf.columns:
            tdf = df_waf['Run#' + wno]
            cmean = tdf.iloc[:25].mean()
            tmean = tdf.mean()
            tuni = (tdf.max() - tdf.min()) / (tdf.max() + tdf.min()) * 100
        else:
            cmean, tmean, tuni = None, None, None

        tmean_list.append(tmean)
        cmean_list.append(cmean)
        unif_list.append(tuni)

    df_t['waf_mean'] = tmean_list
    df_t['waf_cmean'] = cmean_list
    df_t['waf_uniformity'] = unif_list
    return df_t


def filter_numeric_cols(df, keyword):
    """키워드가 포함된 숫자형 컬럼 목록 추출"""
    return [
        c for c in df.columns
        if keyword.lower() in c.lower() and pd.api.types.is_numeric_dtype(df[c])
    ]


def trend_grid(df, cols):
    """컬럼별 계단형 추이 + 평균(노랑) / 평균±3σ(파랑·빨강) 관리선"""
    nrow = int(np.ceil(len(cols) / 2))
    fig, axes = plt.subplots(nrow, 2, figsize=(12, 3 * nrow), squeeze=False)
    for ax in axes.flat[len(cols):]:
        ax.axis("off")

    ticks, labels = None, None
    wafer_col = "WaferNo" if "WaferNo" in df.columns else ("chA_VIR_Recipe_Name" if "chA_VIR_Recipe_Name" in df.columns else None)
    if wafer_col:
        wafer_series = df[wafer_col].astype(str)
        run_no = wafer_series.str.extract(r"(\d+)$")[0].fillna(wafer_series)
        start = run_no.ne(run_no.shift())
        ticks, labels = df.index[start], run_no[start]

    for ax, col in zip(axes.flat, cols):
        s = df[col].replace(0, np.nan)
        m, sd = s.mean(), s.std()

        ax.plot(df.index, s, color="steelblue", drawstyle='steps-post')
        ax.axhline(m + 3 * sd, color="b", ls="--", lw=2)
        ax.axhline(m, color="y", ls="-.", lw=2.5)
        ax.axhline(m - 3 * sd, color="r", ls="--", lw=2)
        ax.set_title(col, fontsize=10)

        if ticks is not None:
            ax.set_xticks(ticks)
            ax.set_xticklabels(labels, rotation=45)

    fig.tight_layout()
    return fig


# ==============================================================================
# 2. 웨이퍼 좌표 및 Heatmap / Contour (메뉴 2, 3)
# ==============================================================================
def wafer_map(df_waf, run="Run#1"):
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    sc = ax.scatter(
        df_waf["x"], df_waf["y"], c=df_waf[run],
        cmap="coolwarm", s=300, alpha=0.9, edgecolors="gray", linewidths=0.8
    )
    for _, r in df_waf.iterrows():
        ax.text(r["x"], r["y"], int(r["site"]), ha="center", va="center", fontsize=9, fontweight="bold")

    cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.06)
    cb.set_label(f"{run} colorbar", fontsize=9)

    ax.set_xlim(-165, 165)
    ax.set_ylim(-165, 165)
    ax.set_xticks(range(-150, 151, 50))
    ax.set_yticks(range(-150, 151, 50))
    ax.set_aspect("equal")
    ax.grid(True, linestyle="-", alpha=0.5)
    ax.set_axisbelow(True)
    ax.set_xlabel("X", fontsize=9)
    ax.set_ylabel("Y", fontsize=9)
    ax.set_title("Wafer Measurement Locations and Values", fontsize=11)
    plt.tight_layout()
    return fig


def interp_wafer(df_waf, run, n=100, r_max=145):
    g = np.linspace(-150, 150, n)
    X, Y = np.meshgrid(g, g)
    rbf = RBFInterpolator(df_waf[["x", "y"]].values, df_waf[run].values, kernel="thin_plate_spline")
    Z = rbf(np.c_[X.ravel(), Y.ravel()]).reshape(X.shape)
    Z[np.hypot(X, Y) > r_max] = np.nan
    return X, Y, Z


def heatmap_grid(df_waf, runs, fixed=True, vmin=3000, vmax=3900):
    ncol = min(5, len(runs))
    nrow = int(np.ceil(len(runs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3 * ncol, 3 * nrow + (0.8 if fixed else 0)), squeeze=False)
    for ax in axes.flat[len(runs):]:
        ax.axis("off")

    for ax, run in zip(axes.flat, runs):
        X, Y, Z = interp_wafer(df_waf, run)
        kw = dict(vmin=vmin, vmax=vmax) if fixed else {}
        im = ax.pcolormesh(X, Y, Z, cmap="coolwarm", shading="auto", **kw)
        ax.set_title(f"{run}:{int(df_waf[run].mean())}", fontsize=9)
        ax.set_xlim(-150, 150)
        ax.set_ylim(-150, 150)
        ax.set_aspect("equal")
        ax.set_xticks([-100, 0, 100])
        ax.set_yticks(range(-150, 151, 50))
        ax.tick_params(labelsize=7)
        if not fixed:
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).ax.tick_params(labelsize=6)

    fig.tight_layout()
    if fixed:
        fig.subplots_adjust(top=0.88)
        cax = fig.add_axes([0.3, 0.94, 0.4, 0.025])
        cb = fig.colorbar(plt.cm.ScalarMappable(Normalize(vmin, vmax), "coolwarm"), cax=cax, orientation="horizontal")
        cb.set_ticks(range(3000, 3901, 200))
        cb.ax.xaxis.set_ticks_position("top")
        cb.ax.tick_params(labelsize=7)
        cb.ax.set_title("Measurement Value (Range: 2800 - 4000)", fontsize=9, pad=3)
    return fig


def contour_grid(df_waf, runs):
    ncol = min(5, len(runs))
    nrow = int(np.ceil(len(runs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 4.4 * nrow), squeeze=False)
    for ax in axes.flat[len(runs):]:
        ax.axis("off")

    for i, (ax, run) in enumerate(zip(axes.flat, runs)):
        X, Y, Z = interp_wafer(df_waf, run, n=120)
        cf = ax.contourf(X, Y, Z, levels=20, cmap="RdYlBu_r")
        cl = ax.contour(X, Y, Z, levels=cf.levels, colors="k", linewidths=0.6)
        ax.clabel(cl, cl.levels[::2], fontsize=6, fmt="%d")
        ax.scatter(df_waf["x"], df_waf["y"], c="white", s=6, label="Measurement Points")
        ax.add_patch(plt.Circle((0, 0), 150, fill=False, ls="--", color="gray", lw=0.8))
        ax.set_xlim(-150, 150)
        ax.set_ylim(-200, 200)
        ax.set_aspect("equal")
        ax.set_xticks(range(-150, 151, 50))
        ax.set_yticks(range(-200, 201, 50))
        ax.tick_params(labelsize=7)
        ax.grid(True, alpha=0.5)
        ax.set_title(f"{run} Wafer Thickness (PECVD)", fontsize=9)
        ax.set_xlabel("X Position (mm)", fontsize=7)
        ax.set_ylabel("Y Position (mm)", fontsize=7)
        if i == len(runs) - 1:
            ax.legend(loc="upper right", fontsize=7)
    fig.tight_layout()
    return fig


# ==============================================================================
# 3. 분산분석 ANOVA (메뉴 4)
# ==============================================================================
def add_center_avg(df_waf, ids=CENTER_IDS, name=CENTER_COL):
    """동일 조건 웨이퍼들의 49개 좌표별 두께 평균을 가상의 웨이퍼 컬럼('Run#Center')으로 추가"""
    d = df_waf.copy()
    d[name] = d[[f'Run#{w}' for w in ids]].mean(axis=1)
    return d


def anova_pro(df_waf, target='Prerun1'):
    wafer_cols = [c for c in df_waf.columns if c.startswith('Run#') or c.startswith('Prerun')]
    anovali = []
    for col in wafer_cols:
        f_val, p_val = stats.f_oneway(df_waf[col], df_waf[target])
        anovali.append({'wafer': col, 'p_val': p_val, 'f_val': f_val})
    return pd.DataFrame(anovali).sort_values(by='f_val').reset_index(drop=True)


def plot_anova_boxplot(df_waf, target='Prerun1', k_sigma=3):
    """웨이퍼별 박스플롯 (관리선: Target 평균 ± k_sigma·σ, 이탈 웨이퍼 주황색 강조)"""
    wafer_cols = [c for c in df_waf.columns if c.startswith('Run#') or c.startswith('Prerun')]
    target_data = df_waf[target].dropna()
    mean_val, std_val = target_data.mean(), target_data.std()
    upper, lower = mean_val + k_sigma * std_val, mean_val - k_sigma * std_val

    data_to_plot = [df_waf[col].dropna() for col in wafer_cols]
    diff_wafers = {col for col, d in zip(wafer_cols, data_to_plot) if d.max() > upper or d.min() < lower}

    fig, ax = plt.subplots(figsize=(14, 7))
    bp = ax.boxplot(data_to_plot, patch_artist=True)
    for patch, col in zip(bp['boxes'], wafer_cols):
        patch.set_facecolor('#FFA500' if col in diff_wafers else '#FFFF00')

    ax.axhline(upper, color='red', linestyle='-', linewidth=1.5)
    ax.axhline(mean_val, color='y', linestyle='-', linewidth=1.5)
    ax.axhline(lower, color='blue', linestyle='-', linewidth=1.5)
    ax.set_ylabel('thickness std')
    ax.set_xlabel('wafer Id')
    ax.set_xticks(range(1, len(wafer_cols) + 1))
    ax.set_xticklabels(wafer_cols, rotation=45)
    for tick_label in ax.get_xticklabels():
        tick_label.set_color('red' if tick_label.get_text() in diff_wafers else 'black')
    fig.tight_layout()
    return fig


def plot_anova_chart(df_waf, target='Prerun1'):
    df_sorted = anova_pro(df_waf, target=target)
    fig, ax1 = plt.subplots(figsize=(8.5, 4.4))
    ax2 = ax1.twinx()
    x = np.arange(len(df_sorted))

    bars = ax1.bar(x, df_sorted['f_val'], color='skyblue', edgecolor='black', linewidth=1.2, width=0.5, label='F-통계량')
    ax1.set_xticks(x)
    ax1.set_xticklabels(df_sorted['wafer'], rotation=90)
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.set_axisbelow(True)
    ax1.bar_label(bars, fmt='%.2f', padding=1, fontsize=10)

    ax2.plot(x, df_sorted['p_val'], color='red', linewidth=2, label='p_val')
    ax2.set_ylim(-0.05, 1.05)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc='upper center', title='범례')
    fig.tight_layout()
    return fig


# ==============================================================================
# 4. 공통 웨이퍼 집계 유틸리티 (메뉴 5, 9, 10, 11 공용)
# ==============================================================================
def wafer_table(df_recipe, df_waf):
    """웨이퍼 1장당 1행: 셋포인트(증착 구간 중앙값) + 두께 평균 + 엣지 롤오프"""
    d = df_recipe[df_recipe['rep_Si2H6'] > 0]
    rep_cols = list(FACTORS.values())
    tbl = d.groupby('WaferNo', sort=False)[rep_cols].median()
    tbl['waf_mean'] = d.groupby('WaferNo', sort=False)['waf_mean'].first()
    tbl['waf_uniformity'] = d.groupby('WaferNo', sort=False)['waf_uniformity'].first()
    tbl['edge_rolloff'] = [df_waf[f'Run#{w}'].iloc[25:].mean() - df_waf[f'Run#{w}'].iloc[:25].mean() for w in tbl.index]
    tbl.index = tbl.index.astype(int)
    return tbl.sort_index()


def split_center_factor(tbl, rtol=0.005):
    """센터 웨이퍼(6개 인자 모두 중앙값)와 인자별 '하나만 바꾼' 웨이퍼를 구분"""
    rep_cols = list(FACTORS.values())
    center_val = tbl[rep_cols].median()
    is_c = pd.DataFrame({c: (tbl[c] - center_val[c]).abs() <= rtol * abs(center_val[c]) for c in rep_cols})
    center_ids = tbl.index[is_c.all(axis=1)]
    factor_ids = {}
    for name, col in FACTORS.items():
        others = [c for c in rep_cols if c != col]
        factor_ids[name] = tbl.index[(~is_c[col]) & is_c[others].all(axis=1)]
    return center_val, center_ids, factor_ids


def get_center_mean_thk(df_recipe, df_waf):
    """센터 웨이퍼들의 평균 두께 반환"""
    tbl_w = wafer_table(df_recipe, df_waf)
    _, c_ids, _ = split_center_factor(tbl_w)
    return float(tbl_w.loc[c_ids, 'waf_mean'].mean())


# ==============================================================================
# 5. 공정능력지수(CPK) 및 장비 Setpoint 추종 진단 (메뉴 5, 8)
# ==============================================================================
def result_cpk(df_recipe, df_waf, metric, lsl=None, usl=None):
    """센터 반복 웨이퍼의 결과값으로 Cp/Cpk 및 95% 신뢰구간 계산"""
    tbl = wafer_table(df_recipe, df_waf)
    _, center_ids, _ = split_center_factor(tbl)
    v = tbl.loc[center_ids, metric]
    n, m, sd = len(v), v.mean(), v.std(ddof=1)
    cpu = (usl - m) / (3 * sd) if usl is not None else np.nan
    cpl = (m - lsl) / (3 * sd) if lsl is not None else np.nan
    cpk = np.nanmin([cpu, cpl])
    cp = (usl - lsl) / (6 * sd) if (usl is not None and lsl is not None) else np.nan
    half = 1.96 * np.sqrt(1 / (9 * n) + cpk ** 2 / (2 * (n - 1)))
    return {
        'values': v, 'n': n, 'mean': m, 'std': sd, 'Cp': cp, 'Cpk': cpk,
        'Cpk 하한(95%)': cpk - half, 'Cpk 상한(95%)': cpk + half
    }


def plot_result_cpk(res, metric_name, lsl=None, usl=None):
    """센터 웨이퍼 값(점)과 규격(LSL/USL), 평균 표시"""
    v = res['values']
    fig, ax = plt.subplots(figsize=(11, 3.2))
    if lsl is not None and usl is not None:
        ax.axvspan(lsl, usl, color='lightgreen', alpha=0.25, zorder=0)
    for x, lab in ((lsl, 'LSL'), (usl, 'USL')):
        if x is not None:
            ax.axvline(x, color='r', ls='--', lw=2, zorder=1)
            ax.text(x, 1.32, f'{lab} {x:g}', color='r', ha='center', va='bottom', fontsize=10)
    ax.axvline(res['mean'], color='y', ls='-.', lw=2.5, zorder=1, label=f"평균 {res['mean']:.2f}")
    ax.scatter(v.values, np.ones(len(v)), color='blue', edgecolors='black', s=150, linewidths=1, zorder=3,
               label=f"센터 웨이퍼 (n={res['n']}, σ={res['std']:.2f})")
    for w, x in v.items():
        ax.annotate(f'#{w}', (x, 1), textcoords='offset points', xytext=(0, 12), ha='center', fontsize=10)
    xs = [x for x in (lsl, usl, *v.values) if x is not None]
    pad = (max(xs) - min(xs)) * 0.08 or 1
    ax.set_xlim(min(xs) - pad, max(xs) + pad)
    ax.set_ylim(0.6, 1.6)
    ax.set_yticks([])
    ax.set_xlabel(metric_name)
    ax.set_title(
        f"공정 결과 능력 : {metric_name}   (Cpk {res['Cpk']:.2f}, 95% 구간 {res['Cpk 하한(95%)']:.2f} ~ {res['Cpk 상한(95%)']:.2f})",
        fontsize=12, pad=18
    )
    ax.grid(True, axis='x', ls='--', alpha=0.5)
    ax.legend(loc='lower right', fontsize=9)
    fig.tight_layout()
    return fig


def tracking_diagnosis(df_recipe, tol_pct, skip_sec=3, skip_end=1):
    """웨이퍼 x 태그별 셋포인트 추종 진단 (증착 구간, 시작 skip_sec초 / 끝 skip_end초 제외)"""
    d = df_recipe[df_recipe['rep_Si2H6'] > 0].copy()
    d['t'] = d.groupby('WaferNo', sort=False).cumcount()
    rows = []
    for w, g in d.groupby('WaferNo', sort=False):
        last_t = g['t'].max()
        for tag in TRACK_TAGS:
            sp, fl = g[f'rep_{tag}'].astype(float), g[f'flow_{tag}'].astype(float)
            tol = abs(sp) * tol_pct[tag] / 100
            dev_all = fl - sp
            out_all = (dev_all.abs() > tol).to_numpy()
            body = (g['t'] <= last_t - skip_end).to_numpy()
            settle = int(np.nonzero(out_all & body)[0].max()) + 1 if (out_all & body).any() else 0
            end_out = bool(out_all[~body].any()) if skip_end > 0 else False

            m = (g['t'] >= skip_sec) & (g['t'] <= last_t - skip_end)
            f, s_, dv, tl = fl[m], sp[m], dev_all[m], tol[m]
            sp0 = float(s_.mean())
            off, std = float(dv.mean()), float(f.std(ddof=1))
            drift = float(f.iloc[-1] - f.iloc[0])
            n_out = int((dv.abs() > tl).sum())
            half = tol_pct[tag] / 2

            if n_out >= 3:
                verdict, why = '조치', f'허용오차 이탈 {n_out}초'
            elif n_out > 0:
                verdict, why = '주의', f'일시 이탈 {n_out}초'
            elif end_out:
                verdict, why = '주의', '마지막 구간 이탈(스텝 전환 추정)'
            elif abs(off) / sp0 * 100 > half:
                verdict, why = '주의', '평균 치우침'
            elif abs(drift) / sp0 * 100 > half:
                verdict, why = '주의', f'구간 내 변화 {drift:+.1f}'
            else:
                verdict, why = '정상', '변동 없음(분해능 이하)' if std == 0 else ''

            rows.append({
                'WaferNo': int(w), '태그': tag, '셋포인트': sp0, '평균 오프셋': off,
                '오프셋(%)': off / sp0 * 100, 'std': std, '구간 변화': drift,
                '이탈 초수': n_out, '안정화 시간(s)': settle, '판정': verdict, '사유': why
            })
    return pd.DataFrame(rows)


def tracking_matrix(diag):
    """웨이퍼(행) x 태그(열) 판정 표"""
    order = list(dict.fromkeys(diag['WaferNo']))
    return diag.pivot(index='WaferNo', columns='태그', values='판정').reindex(index=order, columns=TRACK_TAGS)


def get_tracking_report(df_recipe, tol_eq, skip_sec):
    """셋포인트 추종 진단 매트릭스 및 이상(주의/조치) 내역 테이블 반환"""
    diag = tracking_diagnosis(df_recipe, {tg: tol_eq for tg in TRACK_TAGS}, skip_sec)
    mat = tracking_matrix(diag).T.rename_axis('태그')
    mat.columns = [f"#{c}" for c in mat.columns]
    bad = diag[diag['판정'] != '정상'][['WaferNo', '태그', '판정', '사유', '평균 오프셋', '이탈 초수', '안정화 시간(s)']]
    return mat, bad


def get_flagged_wafers(df_recipe, tag, tol_t):
    """특정 태그에서 허용오차 기준 정상 판정이 아닌 웨이퍼 번호 목록 반환"""
    diag = tracking_diagnosis(df_recipe, {tg: tol_t for tg in TRACK_TAGS})
    options = list(dict.fromkeys(df_recipe['WaferNo']))
    flagged = [w for w in diag[(diag['태그'] == tag) & (diag['판정'] != '정상')]['WaferNo'] if w in options]
    return options, flagged


# ==============================================================================
# 6. 레시피 상관계수 및 OLS (메뉴 6, 7)
# ==============================================================================
def corr_heatmap(df_recipe):
    """레시피 셋포인트(rep_*)와 웨이퍼 결과(waf_mean, waf_uniformity)의 상관계수 히트맵"""
    cols = [c for c in df_recipe.columns if c.startswith('rep_')] + ['waf_mean', 'waf_uniformity']
    corr = df_recipe[cols].astype(float).corr()

    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    im = ax.imshow(corr.values, cmap='Blues', vmin=corr.values.min(), vmax=corr.values.max())

    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=90)
    ax.set_yticklabels(cols)
    for s in ax.spines.values():
        s.set_visible(False)

    for i in range(len(cols)):
        for j in range(len(cols)):
            r, g, b, _ = im.cmap(im.norm(corr.iat[i, j]))
            lum = 0.299 * r + 0.587 * g + 0.114 * b
            ax.text(j, i, f'{corr.iat[i, j]:.2f}', ha='center', va='center',
                    color='.15' if lum > 0.408 else 'w', fontsize=11)

    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.outline.set_visible(False)
    fig.tight_layout()
    return fig


def prepare_ols_data(df_recipe, mode, target):
    """recipe 또는 flow 모드에 맞는 OLS 입력 데이터프레임 구성"""
    feature_cols = df_recipe.columns[1:7].tolist() if mode == 'recipe' else df_recipe.columns[7:13].tolist()
    cols = ['WaferNo'] + feature_cols + [target]
    return df_recipe[cols]


def OLS_pro(df, target):
    scaler = StandardScaler()
    y = df[target]
    x = df.drop(['WaferNo', target], axis=1)
    X_scaled = pd.DataFrame(scaler.fit_transform(x), columns=x.columns, index=x.index)
    X_final = sm.add_constant(X_scaled)

    results = sm.OLS(y, X_final).fit()

    dic_X = {'WaferNo': df['WaferNo'].to_list()}
    for col in x.columns:
        dic_X[col] = x[col].to_list()
    df_X = pd.DataFrame(dic_X)

    df_result = pd.DataFrame({
        'Actual_y': y,
        'Predicted_y': results.fittedvalues,
        'diff': (y - results.fittedvalues) / y * 100
    })
    df_result = pd.concat([df_result, df_X], axis=1).drop_duplicates().sort_values(by='Actual_y')

    coeff_df = pd.DataFrame({
        'Coefficient': results.params,
        'Std. error': results.bse,
        't-value': results.tvalues,
        'P-value': results.pvalues
    })
    return results.summary(), df_result, coeff_df, results.rsquared


def plot_ols(df_result, coeff_df, target, r2):
    """왼쪽: 실제값 vs 예측값 산점도(+ y=x 기준선), 오른쪽: 표준화 계수(영향도) 막대그래프"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.5))

    actual, pred = df_result['Actual_y'], df_result['Predicted_y']
    ax1.scatter(actual, pred, color='blue', edgecolors='black', s=150, linewidths=1, zorder=3)
    lo, hi = actual.min(), actual.max()
    ax1.plot([lo, hi], [lo, hi], color='red', linestyle='--', linewidth=2.5, zorder=2)
    ax1.set_xlabel(f'Actual {target}')
    ax1.set_ylabel(f'Predicted {target}')
    ax1.set_title(f'3) 모델이 얼마나 잘 맞췄나? (R2: {r2:.3f})', fontsize=12)

    coef = coeff_df['Coefficient'].drop('const', errors='ignore').sort_values()
    ax2.barh(coef.index, coef.values, color='skyblue', height=0.5)
    ax2.set_xlabel('Coefficient Value')
    ax2.set_title('4) 어떤 인자가 가장 중요한가 (Standardized Coef)', fontsize=12)

    fig.tight_layout()
    return fig


def solve_recipe_for_target(tbl, target_mean, use=None, lam=0.05):
    """허용오차 제약 없이 OLS 예측 두께가 target_mean(예: 3300 Å)에 가장 일치하는 레시피 탐색"""
    models, use = fit_recipe_models(tbl, use)
    lo, hi = tbl[OPT_FACTORS].min(), tbl[OPT_FACTORS].max()
    center = tbl[OPT_FACTORS].median()
    span = (hi[use] - lo[use]).replace(0, 1).values
    zc = (center[use].values - lo[use].values) / span
    bm, bu = models['mean'].params.values, models['uniformity'].params.values

    xof = lambda z: lo[use].values + z * span
    pm = lambda z: bm @ np.r_[1.0, xof(z)]
    pu = lambda z: bu @ np.r_[1.0, xof(z)]
    bnds = [(0, 1)] * len(use)

    rng = np.random.default_rng(0)
    starts = np.vstack([zc, rng.random((30, len(use)))])
    best = None
    cons = [{'type': 'eq', 'fun': lambda z: pm(z) - target_mean}]

    for z0 in starts:
        r = minimize(
            lambda z: pu(z) + lam * np.sum((z - zc) ** 2),
            z0, bounds=bnds, constraints=cons, method='SLSQP'
        )
        if r.success and abs(pm(r.x) - target_mean) <= 1e-3 and (best is None or r.fun < best.fun):
            best = r

    exact = best is not None
    if not exact:
        for z0 in starts:
            r = minimize(
                lambda z: (pm(z) - target_mean) ** 2 + lam * np.sum((z - zc) ** 2),
                z0, bounds=bnds, method='L-BFGS-B'
            )
            if best is None or r.fun < best.fun:
                best = r

    x = xof(best.x)
    recipe = center.copy()
    recipe[use] = x
    Xn = pd.DataFrame([np.r_[1.0, x]], columns=models['mean'].params.index)
    sm_ = models['mean'].get_prediction(Xn).summary_frame(alpha=0.05).iloc[0]
    su_ = models['uniformity'].get_prediction(Xn).summary_frame(alpha=0.05).iloc[0]

    out = pd.DataFrame({
        '인자': [c.replace('rep_', '') for c in OPT_FACTORS],
        '센터 레시피': center.values,
        '목표 맞춤 레시피': recipe.values,
        '실험 최소': lo.values,
        '실험 최대': hi.values,
        '변화율(%)': (recipe.values / center.values - 1) * 100,
    })
    pred = {
        'mean': float(sm_['mean']),
        'uni': float(su_['mean']),
        'err': float(sm_['mean'] - target_mean),
        'exact': exact,
        'R2_mean': float(models['mean'].rsquared),
        'R2_uni': float(models['uniformity'].rsquared),
    }
    return out, pred


# ==============================================================================
# 7. 장비 설정값 및 계측값(flow) 시간 변화 (메뉴 8)
# ==============================================================================
def plot_flow_wafer(df_recipe, wafers):
    """선택한 웨이퍼들의 장비 계측값(flow)을 태그별로 시간(초)에 따라 표시"""
    d = df_recipe[df_recipe['rep_Si2H6'] > 0].copy()
    d['t'] = d.groupby('WaferNo', sort=False).cumcount()
    colors = ['C0', 'C2', 'C1', 'C3', 'C4', 'C5']
    styles = ['-', '--', ':']

    fig, axes = plt.subplots(3, 2, figsize=(12, 10), squeeze=False)
    for ax, tag in zip(axes.flat, TRACK_TAGS):
        vals = []
        for i, w in enumerate(wafers):
            g = d[d['WaferNo'].astype(str) == str(w)]
            ax.plot(g['t'], g[f'flow_{tag}'], color=colors[i % 6], ls=styles[i % 3], lw=2.4, label=f'#{w}')
            vals.append(g[f'flow_{tag}'])
        v = pd.concat(vals)
        mid = (v.max() + v.min()) / 2
        if v.max() - v.min() < 0.02 * abs(mid):
            ax.set_ylim(mid - 0.01 * abs(mid), mid + 0.01 * abs(mid))
        ax.ticklabel_format(axis='y', useOffset=False, style='plain')
        ax.set_title(tag, fontsize=12)
        ax.set_xlabel('time [sec]', fontsize=11)
        ax.set_ylabel(f'계측값 ({TAG_UNITS[tag]})', fontsize=11)
        ax.grid(True, ls='--', alpha=0.5)
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=len(wafers), fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


def plot_signal_trace(df_recipe, tag, wafers, tol_pct=2.0):
    """선택한 웨이퍼의 실측값이 증착 30초 동안 설정값을 어떻게 따라갔는지 표시"""
    d = df_recipe[df_recipe['rep_Si2H6'] > 0].copy()
    d['t'] = d.groupby('WaferNo', sort=False).cumcount()
    d['dev'] = (d[f'flow_{tag}'].astype(float) - d[f'rep_{tag}'].astype(float)) / d[f'rep_{tag}'].astype(float) * 100
    lim = tol_pct * 4

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.axhspan(-tol_pct, tol_pct, color='skyblue', alpha=0.15, zorder=0)
    ax.axhline(tol_pct, color='b', ls='--', lw=2, zorder=1, label=f'허용오차 +{tol_pct:g}%')
    ax.axhline(0, color='y', ls='-.', lw=2, zorder=1, label='설정값')
    ax.axhline(-tol_pct, color='r', ls='--', lw=2, zorder=1, label=f'허용오차 -{tol_pct:g}%')
    for w, g in d.groupby('WaferNo', sort=False):
        if w not in wafers:
            ax.plot(g['t'], g['dev'].clip(-lim, lim), color='lightgray', lw=1, zorder=2)

    cmap = plt.get_cmap('tab10')
    for i, w in enumerate(wafers):
        g = d[d['WaferNo'] == w]
        ax.plot(g['t'], g['dev'].clip(-lim, lim), color=cmap(i % 10), lw=2.2, marker='o', ms=3.5, zorder=4, label=f'#{w}')
        for sign, mk in ((1, '^'), (-1, 'v')):
            out = g[g['dev'] * sign > lim]
            ax.scatter(out['t'], [sign * lim] * len(out), marker=mk, s=90, color=cmap(i % 10), edgecolors='black', zorder=5)

    ax.set_ylim(-lim * 1.08, lim * 1.08)
    ax.set_xlabel('증착 시작 후 경과 시간 (초)')
    ax.set_ylabel('설정값 대비 편차 (%)')
    ax.set_title(f'{tag} : 설정값 추종 (회색 = 전체 웨이퍼, ▲▼ = 보이는 범위 밖 값)', fontsize=12)
    ax.grid(True, ls='--', alpha=0.5)
    ax.legend(loc='upper right', fontsize=9, ncol=2)
    fig.tight_layout()
    return fig


# ==============================================================================
# 8. 요인별 효과 Main Effect (메뉴 9)
# ==============================================================================
def _thk_stats(s):
    """THK 평균과 uniformity(%) = (max-min)/(max+min)*100"""
    return s.mean(), (s.max() - s.min()) / (s.max() + s.min()) * 100


def group_split_table(df_recipe, df_waf, wafers, factor, n_inner=None):
    """그룹 웨이퍼의 THK 평균과 Uniformity(%)"""
    tbl = wafer_table(df_recipe, df_waf)
    if factor:
        wafers = sorted(wafers, key=lambda w: tbl.at[w, FACTORS[factor]])
    rows = []
    for w in wafers:
        s = df_waf[f'Run#{w}']
        thk, nu = _thk_stats(s if n_inner is None else s.iloc[:n_inner])
        sp = '-'
        if factor:
            sp = tbl.at[w, FACTORS[factor]]
            if factor == 'Power':
                sp = round(sp, -1)
        rows.append({'WaferNo': int(w), '설정값': sp, 'THK Avg. (Å)': thk, 'Uniformity (%)': nu})
    return pd.DataFrame(rows)


def plot_group_split(df_recipe, df_waf, wafers, factor, n_inner=None):
    """왼쪽: THK 평균, 오른쪽: Uniformity(%) 를 웨이퍼(설정값) 순서로 표시"""
    tab = group_split_table(df_recipe, df_waf, wafers, factor, n_inner)
    region = 'Total points (49)' if n_inner is None else f'Center points ({n_inner})'
    labels = [f"{sp:g} (#{w})" if factor else f"#{w}" for sp, w in zip(tab['설정값'], tab['WaferNo'].astype(int))]
    xlabel = f"{FACTOR_NAMES[factor]} (#wafer)" if factor else '동일 조건 (#wafer)'
    x = np.arange(len(tab))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, col, title, fmt in (
        (axes[0], 'THK Avg. (Å)', '1) 평균 두께', '{:.0f}'),
        (axes[1], 'Uniformity (%)', '2) 균일도 NU : 낮을수록 균일', '{:.2f}%')
    ):
        ax.plot(x, tab[col], color='steelblue', lw=1.5, zorder=2)
        ax.scatter(x, tab[col], color='blue', edgecolors='black', s=170, linewidths=1, zorder=3)
        for xi, v in zip(x, tab[col]):
            ax.annotate(fmt.format(v), (xi, v), textcoords='offset points', xytext=(0, 14), ha='center', fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=12)
        ax.set_xlim(-0.5, len(tab) - 0.5)
        ax.margins(y=0.2)
        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel(col, fontsize=11)
        ax.set_title(f'{title}  [{region}]', fontsize=12)
        ax.grid(True, ls='--', alpha=0.5)
    fig.tight_layout()
    return fig, tab


# ==============================================================================
# 9. Thickness 최적레시피 탐색 및 후보 비교 (메뉴 10)
# ==============================================================================
def opt_wafer_table(df_recipe, mean_col='waf_mean'):
    """웨이퍼 1장당 1행 : 설정값(중앙값) + thickness 평균 + uniformity"""
    d = df_recipe[df_recipe['rep_Si2H6'] > 0]
    g = d.groupby('WaferNo', sort=False)
    t = g[OPT_FACTORS].median()
    t['mean'] = g[mean_col].first()
    t['uniformity'] = g['waf_uniformity'].first()
    return t


def opt_display_table(df_recipe):
    """웨이퍼 1장당 1행 : rep_*, flow_* (증착 구간 평균) + waf_mean, waf_cmean, waf_uniformity"""
    d = df_recipe[df_recipe['rep_Si2H6'] > 0]
    g = d.groupby('WaferNo', sort=False)
    cols = [c for c in d.columns if c.startswith('rep_') or c.startswith('flow_')]
    t = g[cols].mean()
    for c in ('waf_mean', 'waf_cmean', 'waf_uniformity'):
        t[c] = g[c].first()
    return t


def fit_recipe_models(tbl, use=None):
    """thickness, uniformity 각각 OLS 모델 학습"""
    use = use or OPT_FACTORS
    # 값이 하나뿐인(상수) 인자는 회귀에 넣을 수 없으므로 제외 (센터값 고정으로 처리)
    use = [c for c in use if tbl[c].nunique() > 1]
    if not use:
        raise ValueError('선택한 인자가 모두 한 가지 값뿐이라 회귀할 수 없습니다. 값이 변하는 인자(Power, Si2H6 등)를 선택하세요.')
    # has_constant='add' : 상수 열이 섞여 있어도 절편(const)을 항상 추가 (기본값 'skip'이면 절편이 빠져 계수 개수가 어긋남)
    X = sm.add_constant(tbl[use], has_constant='add')
    return {'mean': sm.OLS(tbl['mean'], X).fit(), 'uniformity': sm.OLS(tbl['uniformity'], X).fit()}, use


def optimize_recipe_thk_first(tbl, target_mean, tol=10.0, use=None, lam=0.05):
    """1순위: |예측 두께 - 목표| <= tol 만족, 2순위: 예측 uniformity(NU) 최소인 레시피 탐색"""
    models, use = fit_recipe_models(tbl, use)
    lo, hi = tbl[OPT_FACTORS].min(), tbl[OPT_FACTORS].max()
    center = tbl[OPT_FACTORS].median()
    span = (hi[use] - lo[use]).replace(0, 1).values
    zc = (center[use].values - lo[use].values) / span
    bm, bu = models['mean'].params.values, models['uniformity'].params.values

    xof = lambda z: lo[use].values + z * span
    pm = lambda z: bm @ np.r_[1.0, xof(z)]
    pu = lambda z: bu @ np.r_[1.0, xof(z)]
    bnds = [(0, 1)] * len(use)

    rng = np.random.default_rng(0)
    starts = np.vstack([zc, rng.random((30, len(use)))])
    best = None
    if tol == 0:
            cons = [{'type': 'eq', 'fun': lambda z: pm(z) - target_mean}]
            obj = lambda z: pu(z) + lam * np.sum((z - zc) ** 2)
    else:
        cons = [
            {'type': 'ineq', 'fun': lambda z: tol - (pm(z) - target_mean)},
            {'type': 'ineq', 'fun': lambda z: tol + (pm(z) - target_mean)}
        ]
        obj = lambda z: pu(z) + 0.1 * ((pm(z) - target_mean) / tol) ** 2 + lam * np.sum((z - zc) ** 2)

    for z0 in starts:
        r = minimize(obj, z0, bounds=bnds, constraints=cons, method='SLSQP')
        if r.success and abs(pm(r.x) - target_mean) <= tol + 1e-6 and (best is None or r.fun < best.fun):
            best = r

    feasible = best is not None
    if not feasible:
        for z0 in starts:
            r = minimize(lambda z: (pm(z) - target_mean) ** 2 + lam * np.sum((z - zc) ** 2), z0, bounds=bnds, method='L-BFGS-B')
            if best is None or r.fun < best.fun:
                best = r

    x = xof(best.x)
    recipe = center.copy()
    recipe[use] = x
    Xn = pd.DataFrame([np.r_[1.0, x]], columns=models['mean'].params.index)
    sm_ = models['mean'].get_prediction(Xn).summary_frame(alpha=0.05).iloc[0]
    su_ = models['uniformity'].get_prediction(Xn).summary_frame(alpha=0.05).iloc[0]

    out = pd.DataFrame({
        '인자': [c.replace('rep_', '') for c in OPT_FACTORS],
        '센터 레시피': center.values, '최적 레시피': recipe.values,
        '실험 최소': lo.values, '실험 최대': hi.values
    })
    out['변화율(%)'] = (out['최적 레시피'] / out['센터 레시피'] - 1) * 100
    out['비고'] = [
        '모델 제외(센터값 고정)' if c not in use else
        ('범위 끝(경계)' if (abs(recipe[c] - lo[c]) < 1e-6 or abs(recipe[c] - hi[c]) < 1e-6) else '')
        for c in OPT_FACTORS
    ]
    pred = {
        'mean': sm_['mean'], 'mean_lo': sm_['obs_ci_lower'], 'mean_hi': sm_['obs_ci_upper'],
        'uni': su_['mean'], 'uni_lo': su_['obs_ci_lower'], 'uni_hi': su_['obs_ci_upper'],
        'R2_mean': models['mean'].rsquared, 'R2_uni': models['uniformity'].rsquared,
        'feasible': feasible, 'err': sm_['mean'] - target_mean
    }
    return out, pred, models


def recipe_vs_flow(df_recipe, recipe):
    """최적 레시피(설정값) 입력 시 장비 실측(flow) 예측 비교 표"""
    t = opt_display_table(df_recipe)
    rows = []
    for tag in TRACK_TAGS:
        m = sm.OLS(t[f'flow_{tag}'], sm.add_constant(t[[f'rep_{tag}']])).fit()
        flow = m.params['const'] + m.params[f'rep_{tag}'] * recipe[tag]
        rows.append({
            'Feature': tag, 'recipe': recipe[tag], 'flow': flow,
            'diff %': (recipe[tag] - flow) / recipe[tag] * 100
        })
    return pd.DataFrame(rows)


def plot_candidates(df):
    """저장한 후보 레시피들의 예측 두께 및 균일도 비교 그래프"""
    names = df['이름'].tolist()
    x = np.arange(len(df))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))

    ax = axes[0]
    y = df['예측 두께(Å)'].values
    for xi, (t, tol) in enumerate(zip(df['목표 두께'], df['허용오차'])):
        if tol > 0:
            ax.fill_between([xi - 0.4, xi + 0.4], t - tol, t + tol, color='red', alpha=0.25, zorder=1,
                            label='목표 ± 허용오차' if xi == 0 else None)
        ax.hlines(t, xi - 0.4, xi + 0.4, color='red', lw=1.5, zorder=2,
                  label='목표 두께' if (xi == 0 and tol == 0) else None)
    ax.errorbar(x, y, yerr=[y - df['두께 하한'].values, df['두께 상한'].values - y], fmt='o', color='blue',
                ecolor='gray', capsize=5, markersize=9, markeredgecolor='black', zorder=3, label='예측 두께 (95% 구간)')
    for xi, v in zip(x, y):
        ax.annotate(f'{v:.0f}', (xi, v), textcoords='offset points', xytext=(14, -4), ha='left', fontsize=12, fontweight='bold')
    ax.set_xlim(-0.6, len(df) - 0.4)
    ax.margins(y=0.08)
    ax.set_ylabel('예측 두께 (Å)', fontsize=11)
    ax.set_title('두께 : 빨간 음영 = 목표 ± 허용오차', fontsize=11)
    ax.legend(fontsize=9, loc='best')

    ax = axes[1]
    u = df['예측 NU(%)'].values
    ax.errorbar(x, u, yerr=[u - df['NU 하한'].values, df['NU 상한'].values - u], fmt='o', color='green',
                ecolor='gray', capsize=5, markersize=9, markeredgecolor='black', zorder=3)
    for xi, v in zip(x, u):
        ax.annotate(f'{v:.2f}', (xi, v), textcoords='offset points', xytext=(14, -4), ha='left', fontsize=12, fontweight='bold')
    ax.set_xlim(-0.6, len(df) - 0.4)
    ax.margins(y=0.15)
    ax.set_ylabel('예측 uniformity NU (%)', fontsize=11)
    ax.set_title('균일도 : 낮을수록 균일 (세로선 = 95% 구간)', fontsize=11)

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=11)
        ax.grid(True, axis='y', ls='--', alpha=0.5)
        ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


# ==============================================================================
# 10. 인자 선별 : 단일 인자 선형회귀 R² (메뉴 11)
# ==============================================================================
def factor_linreg(df_recipe, mean_col='waf_mean', y_key='mean'):
    """인자별 단일 선형회귀 (y = a + b·x, 센터 반복 웨이퍼 6장 포함)"""
    tbl = opt_wafer_table(df_recipe, mean_col)
    centers = [str(w) for w in CENTER_IDS]
    res, data = [], {}
    for _, (ids, factor) in SPLIT_GROUPS.items():
        if factor is None:
            continue
        col = FACTORS[factor]
        use = sorted(set(centers) | {str(w) for w in ids})
        d = tbl.loc[use, [col, y_key]].astype(float)
        d.columns = ['x', 'y']
        lr = stats.linregress(d['x'], d['y'])
        res.append({
            '인자': factor,
            '사용 웨이퍼': ', '.join(str(w) for w in ids if str(w) not in centers) + ' + 센터6',
            'n': len(d),
            '기울기(단위당)': lr.slope,
            'R²': lr.rvalue ** 2,
            'p-value': lr.pvalue,
            '변화폭(Δy)': lr.slope * (d['x'].max() - d['x'].min())
        })
        data[factor] = (d, lr)
    return pd.DataFrame(res).sort_values('R²', ascending=False).reset_index(drop=True), data


def evaluate_factor_screening(df_recipe, resp_key, thr):
    """선형회귀 결과에 R² 기준 판정 컬럼을 추가하고 선별 인자 목록 반환"""
    mean_col, y_key, unit = RESPONSES[resp_key]
    res, data = factor_linreg(df_recipe, mean_col, y_key)
    res['판정'] = ['선별' if r >= thr else '제외' for r in res['R²']]
    picked = res.loc[res['판정'] == '선별', '인자'].tolist()
    return res, data, unit, picked


def plot_factor_linreg(data, res, unit, thr=0.9):
    """인자별 산점도 + 회귀선 (R² >= thr 인 인자는 초록색 제목)"""
    keys = list(res['인자'])
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), squeeze=False)
    for ax, k in zip(axes.flat, keys):
        d, lr = data[k]
        ok = lr.rvalue ** 2 >= thr
        ax.scatter(d['x'], d['y'], s=70, color='blue' if ok else 'gray', edgecolors='black', zorder=3)
        xs = np.linspace(d['x'].min(), d['x'].max(), 20)
        ax.plot(xs, lr.intercept + lr.slope * xs, color='red' if ok else 'gray', lw=1.8)
        ax.set_title(
            f"{k}   R²={lr.rvalue**2:.2f}  ({'선별' if ok else '제외'})",
            fontsize=12, color='green' if ok else 'black', fontweight='bold' if ok else 'normal'
        )
        ax.set_xlabel(f'{k} 설정값', fontsize=11)
        ax.set_ylabel(f'y ({unit})', fontsize=11)
        ax.ticklabel_format(axis='x', useOffset=False, style='plain')
        ax.grid(True, ls='--', alpha=0.5)
    fig.tight_layout()
    return fig