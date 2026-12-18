import sys
import pandas as pd
import streamlit as st
from streamlit.web import cli as stcli
import project2_final_real as pj2



# OS별 한글 폰트 자동 설정
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os 
import platform

system_name = platform.system()

if system_name == 'Windows':
    plt.rc('font', family='Malgun Gothic')
elif system_name == 'Darwin':  # macOS
    plt.rc('font', family='AppleGothic')
else:  # Linux (Streamlit Cloud 등)
    font_path = "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"
    if os.path.exists(font_path):
        fm.fontManager.addfont(font_path)
    font_name = fm.FontProperties(fname=font_path).get_name()
    plt.rcParams["font.family"] = font_name
    plt.rc('font', family='NanumGothic')

# 마이너스 기호 깨짐 방지
plt.rcParams['axes.unicode_minus'] = False
#####


st.set_page_config(page_title='letuin', layout='wide')

MENUS = [
    "1.EDA (데이터 탐색)",
    "2.웨이퍼 좌표",
    "3.웨이퍼 Heatmap",
    "4.분산분석(ANOVA, Analysis of Variance)",
    "5.장비 제어 안정성",
    "6.레시피상관계수",
    "7.최소제곱법:OLS",
    "8.장비 설정값 확인",
    "9.공정 변수 Split 두께",
    "10.thickness 최적레시피",
    "11.인자 선별(선형회귀 R²)",
]


@st.cache_data
def get_all_dataset():
    with st.spinner('데이터 세트를 구성 중입니다...'):
        return pj2.load_data()


# ==============================================================================
# 메뉴별 화면 렌더링 함수 (UI 전용)
# ==============================================================================
def render_eda(menu, df_pecvd, df_waf, df_recipe):
    st.markdown(f"##### {menu}")
    st.write(f"PECVD: {df_pecvd.shape}건 | WAF: {df_waf.shape}건 | Recipe: {df_recipe.shape}건")
    datasets = {"df_pecvd": df_pecvd, "df_waf": df_waf, "df_recipe": df_recipe}
    choice = st.radio("1. 데이터를 선택하세요:", list(datasets.keys()), horizontal=True)
    df_sel = datasets[choice]
    st.dataframe(df_sel, height=300)

    keyword = st.text_input("2. 입력 문자가 있는 컬럼 선택 (대소문자 구분 X):", placeholder="예) setpoint")
    if keyword:
        cols = pj2.filter_numeric_cols(df_sel, keyword)
        if cols:
            st.pyplot(pj2.trend_grid(df_sel, cols))
        else:
            st.warning("해당 문자가 포함된 숫자형 컬럼이 없습니다.")


def render_wafer_coord(menu, df_waf):
    st.markdown(f"##### {menu}")
    run_cols = [c for c in df_waf.columns if c.startswith("Run#") or c == "Prerun1"]
    selected_run = st.selectbox("시각화할 Run 선택:", run_cols, index=0)
    _, col2, _ = st.columns([1, 4, 1])
    with col2:
        st.pyplot(pj2.wafer_map(df_waf, selected_run))


def render_wafer_heatmap(menu, df_waf):
    st.markdown(f"##### {menu}")
    all_runs = [c for c in df_waf.columns if c.startswith(("Run#", "Prerun"))]
    sel = st.multiselect("웨이퍼를 선택하세요: 선택 내용이 없을시에는 모두 프린트 합니다", all_runs)
    fixed = st.radio("thickness value(y축) 고정 :", [True, False], horizontal=True)

    if st.button("함수 실행"):
        runs = sel if sel else all_runs
        st.subheader("Wafer Heatmap Grid")
        st.pyplot(pj2.heatmap_grid(df_waf, runs, fixed))
        st.subheader("Wafer Contour Grid")
        st.pyplot(pj2.contour_grid(df_waf, runs))


def render_anova(menu, df_waf):
    st.markdown(f"##### {menu}")
    box_slot = st.container()
    st.markdown("##### 세 개 이상의 집단 간 평균의 차이가 통계적으로 유의미한지 확인하는 검정 방법")

    df_waf_a = pj2.add_center_avg(df_waf)
    wafer_cols = [c for c in df_waf_a.columns if c.startswith('Run#') or c.startswith('Prerun')]
    options = [f"['{col}', {int(df_waf_a[col].mean())}]" for col in wafer_cols]
    selected_option = st.radio(
        "Target을 선택 하세요:", options, index=wafer_cols.index(pj2.CENTER_COL), horizontal=True
    )
    target_wafer = selected_option.split("'")[1]
    st.caption("Run#Center = 동일 조건 Run #2, 4, 6, 10, 13, 16 의 49개 좌표별 두께 평균 (기준 웨이퍼)")

    with box_slot:
        st.pyplot(pj2.plot_anova_boxplot(df_waf_a, target=target_wafer))
    st.pyplot(pj2.plot_anova_chart(df_waf_a, target=target_wafer))


def render_cpk_and_tracking(df_recipe, df_waf):
    st.markdown("##### CPK(공정능력지수, Process Capability Index)")

    # 1) 공정 결과 Cpk
    st.markdown("###### 1) 이 레시피로 웨이퍼를 규격 안에 만들 수 있는가?")
    c_mean = pj2.get_center_mean_thk(df_recipe, df_waf)

    c1, c2 = st.columns(2)
    target = c1.number_input("목표 두께", value=round(c_mean, 1), step=10.0)
    tol = c2.slider("허용 오차 ±(%)", 0.5, 5.0, 2.0, 0.5)
    lsl, usl = target * (1 - tol / 100), target * (1 + tol / 100)
    res = pj2.result_cpk(df_recipe, df_waf, 'waf_mean', lsl, usl)

    m1, m2, m3 = st.columns(3)
    m1.metric("Cpk", f"{res['Cpk']:.2f}")
    m2.metric("Cpk 95% 구간", f"{res['Cpk 하한(95%)']:.2f} ~ {res['Cpk 상한(95%)']:.2f}")
    m3.metric("σ", f"{res['std']:.2f}")
    st.pyplot(pj2.plot_result_cpk(res, 'thickness 평균', lsl, usl))
    st.caption(f"센터 웨이퍼 {res['n']}장(동일 레시피 반복) 기준 | n이 작아 구간이 넓습니다. 하한이 1.0 미만이면 양호하다고 단정하기 어려워요.")

    # 2) 장비 셋포인트 추종 판정
    st.markdown("###### 2) 장비가 레시피대로 동작했는가?")
    e1, e2 = st.columns(2)
    tol_eq = e1.slider("장비 허용오차 ±(%)", 0.5, 5.0, 2.0, 0.5)
    skip_sec = e2.slider("증착 시작 후 제외 (초)", 0, 10, 3, help="가스·RF·압력이 올라가는 램프 구간 제외")
    mat, bad = pj2.get_tracking_report(df_recipe, tol_eq, skip_sec)

    color = {'정상': 'background-color:#e8f5e9', '주의': 'background-color:#fff3cd', '조치': 'background-color:#f8d7da'}
    sty = mat.style
    st.dataframe((sty.map if hasattr(sty, 'map') else sty.applymap)(lambda v: color.get(v, '')))

    if len(bad):
        st.dataframe(bad.style.format({'평균 오프셋': '{:.2f}'}), hide_index=True)
    else:
        st.success("모든 웨이퍼·태그가 정상입니다.")
    st.caption("조치: 허용오차 밖 3초 이상 | 주의: 1~2초 이탈, 마지막 구간 이탈, 평균 치우침/구간 변화가 허용오차의 절반 초과")


def render_corr(menu, df_recipe):
    st.markdown(f"##### {menu}")
    st.pyplot(pj2.corr_heatmap(df_recipe))


def render_ols(df_recipe):
    st.markdown("##### OLS(Ordinary Least Squares, 최소제곱법)")
    st.markdown("#### 실제 데이터 지점들과 모델 직선 사이의 거리(오차)의 제곱을 모두 더했을 때, 그 값이 최소가 되는 직선을 찾는 방법")
    sel_target = ['waf_cmean', 'waf_mean', 'waf_uniformity']
    chk_target = st.radio('target을 선택하세요:', sel_target, horizontal=True, index=0)
    chk_run = st.radio('recipe와 flow를 선택하세요:', ['recipe', 'flow'], horizontal=True, index=0)

    df_ols = pj2.prepare_ols_data(df_recipe, chk_run, chk_target)
    summary, df_result, coef_df, r2 = pj2.OLS_pro(df_ols, chk_target)
    st.pyplot(pj2.plot_ols(df_result, coef_df, chk_target, r2))
    st.dataframe(df_result)
    st.dataframe(coef_df)
    st.write(summary)

    # 목표 두께(3300 Å) 맞춤 레시피 산출
    st.divider()
    st.markdown("##### 목표 두께 맞춤 레시피 (OLS 회귀식 기반)")
    c1, c2 = st.columns([1, 2])
    mean_basis = c1.radio("두께 기준:", ["waf_mean", "waf_cmean"], horizontal=True, key="ols_recipe_basis")
    target_thk = c2.number_input("목표 두께 (Å)", min_value=2500.0, max_value=4500.0, value=3300.0, step=10.0, key="ols_target_thk")
    use_names = st.multiselect(
        "조절할 인자 (미선택 인자는 센터값 고정):",
        list(pj2.FACTORS.keys()),
        default=["Power", "Pressure", "Si2H6"],
        key="ols_use_factors"
    )
    use_cols = [pj2.FACTORS[k] for k in use_names]

    if not use_cols:
        st.warning("인자를 1개 이상 선택하세요.")
        return

    tbl_o = pj2.opt_wafer_table(df_recipe, mean_basis)
    
    tbl_o = tbl_o[
    (tbl_o['rep_N2O'] == 4000) &
    (tbl_o['rep_TN2'] == 3000) &
    (tbl_o['rep_Pressure'] == 2250) &
    (tbl_o['rep_Temp'] == 400)].copy()

    out, pred = pj2.solve_recipe_for_target(tbl_o, target_thk, use_cols)

    if pred['exact']:
        st.success(f"목표 두께 {target_thk:g} Å 에 정확히 맞춘 레시피입니다 (예측 오차 {pred['err']:+.2f} Å)")
    else:
        st.warning(f"실험 범위 내에서는 {target_thk:g} Å 에 완전히 도달하지 못해 가장 근접한 레시피를 반환했습니다 (예측 오차 {pred['err']:+.1f} Å)")

    m1, m2 = st.columns(2)
    m1.metric("예측 두께 (Å)", f"{pred['mean']:.1f}", f"목표 대비 {pred['err']:+.1f} Å", delta_color="off")
    m2.metric("예측 균일도 NU (%)", f"{pred['uni']:.2f}%")

    st.dataframe(
        out.style.format({
            '센터 레시피': '{:g}',
            '목표 맞춤 레시피': '{:.2f}',
            '실험 최소': '{:g}',
            '실험 최대': '{:g}',
            '변화율(%)': '{:+.1f}%'
        }),
        hide_index=True
    )


def render_eqp_setting(df_recipe):
    st.markdown("##### 장비 설정값 확인")
    view = st.radio("보기 선택:", ["flow/wafer (계측값)", "설정값 추종 (편차 %)"], horizontal=True)
    if view.startswith("flow"):
        st.markdown("###### 웨이퍼 그룹별 장비 계측값(flow)의 시간 변화")
        grp = st.radio("그룹을 선택하세요:", list(pj2.SPLIT_GROUPS.keys()), horizontal=True, key="flow_grp")
        wafers, _ = pj2.SPLIT_GROUPS[grp]
        st.pyplot(pj2.plot_flow_wafer(df_recipe, [str(w) for w in wafers]))
    else:
        st.markdown("###### 증착 30초 동안 실측값이 설정값을 어떻게 따라갔는가?")
        c1, c2 = st.columns(2)
        tag = c1.selectbox("태그를 선택하세요:", pj2.TRACK_TAGS, index=pj2.TRACK_TAGS.index('Pressure'))
        tol_t = c2.slider("허용오차 ±(%)", 0.5, 5.0, 2.0, 0.5)
        options, flagged = pj2.get_flagged_wafers(df_recipe, tag, tol_t)
        sel = st.multiselect(
            "웨이퍼를 선택하세요: (기본값 = 5번 메뉴에서 주의/조치로 판정된 웨이퍼)",
            options, default=flagged, key=f"trace_{tag}_{tol_t}"
        )
        st.pyplot(pj2.plot_signal_trace(df_recipe, tag, sel, tol_t))
        st.caption("밴드 밖으로 나간 구간이 5번 메뉴의 '이탈'이에요. 시작 몇 초의 급변은 가스·RF·압력이 올라가는 램프 구간입니다.")


def render_main_effect(df_recipe, df_waf):
    st.markdown("##### 요인별 효과 (Main Effect) : 그룹별 비교")
    grp = st.radio("그룹을 선택하세요:", list(pj2.SPLIT_GROUPS.keys()), horizontal=True)
    region = st.radio("계측 범위:", list(pj2.REGIONS.keys()), horizontal=True)
    wafers, factor = pj2.SPLIT_GROUPS[grp]
    fig, tab = pj2.plot_group_split(df_recipe, df_waf, wafers, factor, pj2.REGIONS[region])
    st.pyplot(fig)
    st.dataframe(
        tab.style.format({
            '설정값': lambda v: f'{v:g}' if isinstance(v, (int, float)) else v,
            'THK Avg. (Å)': '{:.1f}',
            'Uniformity (%)': '{:.2f}%'
        }),
        hide_index=True
    )


def render_optimal_recipe(menu, df_recipe):
    st.markdown(f"##### {menu}")
    mean_col = st.radio("total mean(49), center mean(25) :", ["waf_mean", "waf_cmean"], horizontal=True)
    disp = pj2.opt_display_table(df_recipe)

    lo_m, hi_m = int(disp[mean_col].min()), int(disp[mean_col].max()) + 1
    t_mean = st.slider("목표 두께 mean (Å)", lo_m, hi_m, min(max(3300, lo_m), hi_m), key=f"opt_mean_{mean_col}")
    tol_thk = st.number_input("두께 허용오차 ± (Å)", min_value=0, max_value=100, value=10, step=1)
    st.markdown(f"### mean : {t_mean} ± {tol_thk} Å")

    use_names = st.multiselect(
        "최적화에 사용할 인자 (선택 안 한 인자는 센터값 고정):",
        list(pj2.FACTORS.keys()),
        default=["Power", "Pressure", "Si2H6"],
        help="기본값 = 두께에 유의한 인자(Power, Pressure, Si2H6). 비유의 인자(N2O, TN2, Temp)를 넣으면 노이즈에 맞춘 해가 나올 수 있어요."
    )
    use = [pj2.FACTORS[k] for k in use_names]
    if not use:
        st.warning("인자를 1개 이상 선택하세요.")
        return

    tbl_o = pj2.opt_wafer_table(df_recipe, mean_col)
    
    # Si2H6와 Power 이외의 공정조건 고정
    tbl_o = tbl_o[
        (tbl_o['rep_N2O'] == 4000) &
        (tbl_o['rep_TN2'] == 3000) &
        (tbl_o['rep_Pressure'] == 2250) &
        (tbl_o['rep_Temp'] == 400)
    ].copy()
    
    try:
        out, pred, _ = pj2.optimize_recipe_thk_first(
            tbl_o, t_mean, tol_thk, use
        )
    except ValueError as e:
        st.warning(str(e))
        return
    
    if pred['feasible']:
        st.success(f"허용오차 ±{tol_thk} Å 만족 — 이 조건에서 NU가 가장 낮은 레시피")
    else:
        st.warning(f"선택한 인자·실험 범위 안에서는 ±{tol_thk} Å 이내로 맞출 수 없어요. 목표에 가장 가까운 레시피입니다 (목표 대비 {pred['err']:+.0f} Å)")

    m1, m2 = st.columns(2)
    m1.metric("예측 두께 (Å)", f"{pred['mean']:.0f}", f"목표 대비 {pred['err']:+.0f}", delta_color="off")
    m2.markdown(
        f"<div style='font-size:14px;color:#555'>예측 균일도 NU (%)</div>"
        f"<div style='font-size:56px;font-weight:700;line-height:1.1'>{pred['uni']:.2f}</div>"
        f"<div style='font-size:13px;color:#777'>95% 예측구간 {pred['uni_lo']:.2f} ~ {pred['uni_hi']:.2f}</div>",
        unsafe_allow_html=True
    )
    recipe = dict(zip(out['인자'], out['최적 레시피']))
    st.dataframe(pj2.recipe_vs_flow(df_recipe, recipe))
    st.caption(
        f"예측 두께 95% 구간 {pred['mean_lo']:.0f}–{pred['mean_hi']:.0f} Å | "
        f"OLS R²: thickness {pred['R2_mean']:.2f}, uniformity {pred['R2_uni']:.2f} (낮음, 참고용)"
    )

    # 조건 저장 및 비교
    saved = st.session_state.setdefault("saved_recipes", [])
    st.markdown("###### 조건 저장 및 비교")
    s1, s2 = st.columns([3, 1])
    default_name = f"후보{len(saved) + 1}"
    name = s1.text_input("저장 이름", value=default_name, key=f"save_name_{len(saved)}")
    s2.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)

    if s2.button("현재 조건 저장", use_container_width=True):
        nm = name.strip() or default_name
        while nm in [r["이름"] for r in saved]:
            nm += "'"
        row = {
            "이름": nm, "기준": mean_col, "목표 두께": t_mean, "허용오차": tol_thk,
            "사용 인자": ", ".join(use_names),
            **{k: round(float(v), 2) for k, v in recipe.items()},
            "예측 두께(Å)": float(pred["mean"]), "두께 하한": float(pred["mean_lo"]), "두께 상한": float(pred["mean_hi"]),
            "예측 NU(%)": float(pred["uni"]), "NU 하한": float(pred["uni_lo"]), "NU 상한": float(pred["uni_hi"])
        }
        saved.append(row)
        st.rerun()

    if saved:
        df_s = pd.DataFrame(saved)
        st.pyplot(pj2.plot_candidates(df_s))
        show = ["이름", "기준", "목표 두께", "허용오차", "사용 인자"] + list(recipe.keys()) + ["예측 두께(Å)", "예측 NU(%)"]
        st.dataframe(
            df_s[show].style.format({"예측 두께(Å)": "{:.0f}", "예측 NU(%)": "{:.2f}", **{k: "{:g}" for k in recipe.keys()}}),
            hide_index=True
        )
        d1, d2, d3 = st.columns([2, 1, 1])
        del_names = d1.multiselect("삭제할 조건", df_s["이름"].tolist())
        d2.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        if d2.button("선택 삭제", use_container_width=True) and del_names:
            st.session_state["saved_recipes"] = [r for r in saved if r["이름"] not in del_names]
            st.rerun()
        d3.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        d3.download_button("CSV 저장", df_s[show].to_csv(index=False).encode("utf-8-sig"), "saved_recipes.csv", use_container_width=True)
    else:
        st.caption("원하는 조건을 만든 뒤 '현재 조건 저장'을 누르면 여러 조건의 예측 두께·균일도를 나란히 비교할 수 있어요.")


def render_factor_screening(menu, df_recipe):
    st.markdown(f"##### {menu}")
    st.markdown("###### 인자별 단일 선형회귀 (y = a + b·설정값) 의 R² 로 영향이 큰 인자를 선별합니다")
    c1, c2 = st.columns([2, 1])
    resp = c1.radio("분석 대상(y):", list(pj2.RESPONSES.keys()), horizontal=True)
    thr = c2.number_input("R² 기준", 0.0, 1.0, 0.9, 0.05)

    res, data, unit, picked = pj2.evaluate_factor_screening(df_recipe, resp, thr)
    if picked:
        st.success(f"R² ≥ {thr:g} 선별 인자: {', '.join(picked)}")
    else:
        st.warning(f"R² ≥ {thr:g} 인 인자가 없습니다. 기준을 낮추거나 다른 y를 선택해 보세요.")

    st.dataframe(
        res.style.format({'기울기(단위당)': '{:.4g}', 'R²': '{:.3f}', 'p-value': '{:.4f}', '변화폭(Δy)': '{:+.1f}'}),
        hide_index=True
    )
    st.pyplot(pj2.plot_factor_linreg(data, res, unit, thr))
    st.caption(
        "각 인자별로 '그 인자만 바꾼 웨이퍼 2장 + 동일 조건(센터) 웨이퍼 6장'(n=8)으로 회귀합니다. "
        "센터 6장의 반복 산포가 노이즈 역할을 해서, R²가 높을수록 효과가 반복 산포보다 확실히 큽니다. "
        "인자당 실험 수준이 3개뿐이라 직선 가정이며, 인자 간 상호작용은 반영되지 않습니다."
    )


# ==============================================================================
# 메인 실행부
# ==============================================================================
def main():
    df_pecvd, df_waf, df_recipe = get_all_dataset()
    menu = st.sidebar.radio("렛유인", MENUS)

    _, center, _ = st.columns([1, 6, 1])
    with center:
        if menu == MENUS[0]:
            render_eda(menu, df_pecvd, df_waf, df_recipe)
        elif menu == MENUS[1]:
            render_wafer_coord(menu, df_waf)
        elif menu == MENUS[2]:
            render_wafer_heatmap(menu, df_waf)
        elif menu == MENUS[3]:
            render_anova(menu, df_waf)
        elif menu == MENUS[4]:
            render_cpk_and_tracking(df_recipe, df_waf)
        elif menu == MENUS[5]:
            render_corr(menu, df_recipe)
        elif menu == MENUS[6]:
            render_ols(df_recipe)
        elif menu == MENUS[7]:
            render_eqp_setting(df_recipe)
        elif menu == MENUS[8]:
            render_main_effect(df_recipe, df_waf)
        elif menu == MENUS[9]:
            render_optimal_recipe(menu, df_recipe)
        elif menu == MENUS[10]:
            render_factor_screening(menu, df_recipe)


if __name__ == "__main__":
    if st.runtime.exists():
        main()
    else:
        sys.argv = ['streamlit', "run", sys.argv[0]]
        sys.exit(stcli.main())
