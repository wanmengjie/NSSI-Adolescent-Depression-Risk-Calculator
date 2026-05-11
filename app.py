"""
NSSI 青少年抑郁风险预测 Web 工具
左右分栏：左=输入变量 | 右=风险结果+SHAP瀑布图
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import matplotlib.font_manager as fm
import os

# 注册中文字体
_ZH_FONT_PATH = r'C:\Windows\Fonts\NotoSansSC-VF.ttf'
if os.path.exists(_ZH_FONT_PATH):
    fm.fontManager.addfont(_ZH_FONT_PATH)
    _ZH_FONT_NAME = fm.FontProperties(fname=_ZH_FONT_PATH).get_name()
    plt.rcParams['font.family'] = _ZH_FONT_NAME
else:
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Noto Sans SC']
plt.rcParams['axes.unicode_minus'] = False

# ============================================================
# 配置
# ============================================================
st.set_page_config(
    page_title="NSSI Depression Risk Calculator",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed"
)

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'model_29feat_xgb.joblib')
FEATURES_ORDER = [
    'JJ4、年龄（单位：岁）', '@5、性别', '@6、受教育总年限（年）',
    '@11、家庭年收入', 'JJ19、是否独生子女', '@38、是否有躯体疾病',
    'gad7_0_21', 'JJ22、是否感到父母有所偏爱', 'JJ24、父母婚姻状态',
    'JJ32、你感觉学业压力如何', 'JJ33、你有多在乎老师同学的评价—老师',
    'JJ33、同学', 'JJ37、你觉得学校的教育方式对你的情绪影响',
    'JJ96、消极想法及行为', '@62、精神障碍家族史', '@7、民族',
    '@10、居住地', '@23、父母文化程度—父亲', '@23、母亲的文化程度',
    'JJ34、学校性质', 'JJ94、在过去一年里，你有没有遇到哪些重要的生',
    '@49、既往被确诊的精神障碍', 'JJ65、是否吸烟',
    'JJ84、您通常每周有多少天做这些活动至少十分钟',
    'JJ86、B、下面请回忆一下您通常每周做的中等强度',
    'JJ89、C、下面回忆一下您通常每周走路花了多少时',
    'JJ132、第一次自伤是几岁',
    # NSSI 总况（新增2个）
    '累计伤害自己的方式', '多少次割伤自己',
]

FEATURE_META = {
    'JJ4、年龄（单位：岁）': {'en': 'Age', 'zh': '年龄', 'type': 'slider', 'min': 12, 'max': 18, 'step': 1},
    '@5、性别': {'en': 'Gender', 'zh': '性别', 'type': 'select',
        'en_options': {1: 'Male', 2: 'Female'},
        'zh_options': {1: '男', 2: '女'}},
    '@6、受教育总年限（年）': {'en': 'Education (years)', 'zh': '受教育年限', 'type': 'slider', 'min': 1, 'max': 18, 'step': 1},
    '@11、家庭年收入': {'en': 'Annual household income', 'zh': '家庭年收入', 'type': 'select',
        'en_options': {1: '<10,000', 2: '10,000-30,000', 3: '30,000-50,000', 4: '50,000-80,000',
                    5: '80,000-100,000', 6: '100,000-200,000', 7: '200,000-500,000', 8: '>500,000', 9: 'Uncertainty'},
        'zh_options': {1: '1万以下', 2: '1-3万', 3: '3-5万', 4: '5-8万',
                    5: '8-10万', 6: '10-20万', 7: '20-50万', 8: '50万以上', 9: '不确定'}},
    'JJ19、是否独生子女': {'en': 'Only child', 'zh': '独生子女', 'type': 'select',
        'en_options': {1: 'Yes', 2: 'No'}, 'zh_options': {1: '是', 2: '否'}},
    '@38、是否有躯体疾病': {'en': 'Physical disease', 'zh': '躯体疾病', 'type': 'select',
        'en_options': {1: 'Yes', 2: 'No'}, 'zh_options': {1: '有', 2: '无'}},
    'gad7_0_21': {'en': 'GAD-7 total score (0-21)', 'zh': '焦虑总分 GAD-7（0-21分）', 'type': 'slider', 'min': 0, 'max': 21, 'step': 1},
    'JJ22、是否感到父母有所偏爱': {'en': 'Parental favoritism', 'zh': '父母偏爱', 'type': 'select',
        'en_options': {-3: 'Preference for siblings', 1: 'Favor me', 2: 'No', 3: 'Other'},
        'zh_options': {-3: '偏爱兄弟姐妹', 1: '偏爱我', 2: '没有偏爱', 3: '其他'}},
    'JJ24、父母婚姻状态': {'en': 'Parental marital status', 'zh': '父母婚姻状态', 'type': 'select',
        'en_options': {1: 'Birth parents', 2: 'Divorced', 3: 'Remarried', 4: 'One/both deceased', 5: 'Other', 6: 'Separated'},
        'zh_options': {1: '原生父母', 2: '离异', 3: '再婚', 4: '一方或双方去世', 5: '其他', 6: '分居'}},
    'JJ32、你感觉学业压力如何': {'en': 'Study stress', 'zh': '学业压力', 'type': 'select',
        'en_options': {1: 'None', 2: 'Light', 3: 'General', 4: 'Heavy', 5: 'Very heavy'},
        'zh_options': {1: '无', 2: '较轻', 3: '一般', 4: '较重', 5: '非常重'}},
    'JJ33、你有多在乎老师同学的评价—老师': {'en': "Care about teacher's evaluation", 'zh': '在乎老师评价', 'type': 'select',
        'en_options': {1: "Don't care", 2: 'Care less', 3: 'General', 4: 'More care', 5: 'Very much'},
        'zh_options': {1: '不在乎', 2: '不太在乎', 3: '一般', 4: '比较在乎', 5: '非常在乎'}},
    'JJ33、同学': {'en': "Care about classmates' evaluation", 'zh': '在乎同学评价', 'type': 'select',
        'en_options': {1: "Don't care", 2: 'Care less', 3: 'General', 4: 'More care', 5: 'Very much'},
        'zh_options': {1: '不在乎', 2: '不太在乎', 3: '一般', 4: '比较在乎', 5: '非常在乎'}},
    'JJ37、你觉得学校的教育方式对你的情绪影响': {'en': "School teaching affects mood", 'zh': '教育方式对情绪的影响', 'type': 'select',
        'en_options': {1: 'Very small', 2: 'Small', 3: 'Average', 4: 'Large', 5: 'Very large'},
        'zh_options': {1: '很小', 2: '较小', 3: '一般', 4: '较大', 5: '很大'}},
    'JJ96、消极想法及行为': {'en': 'Negative thoughts & behaviors', 'zh': '消极想法及行为', 'type': 'select',
        'en_options': {1: 'Had suicidal thoughts', 2: 'Had suicidal behaviors', 3: 'No suicidal thoughts'},
        'zh_options': {1: '有自杀想法', 2: '有自杀行为', 3: '无自杀想法'}},
    '@62、精神障碍家族史': {'en': 'Family history of mental disorder', 'zh': '精神障碍家族史', 'type': 'select',
        'en_options': {1: 'Yes', 2: 'No'}, 'zh_options': {1: '有', 2: '无'}},
    '@7、民族': {'en': 'Ethnicity', 'zh': '民族', 'type': 'select',
        'en_options': {1: 'Han', 2: 'Other'}, 'zh_options': {1: '汉族', 2: '其他'}},
    '@10、居住地': {'en': 'Residence', 'zh': '居住地', 'type': 'select',
        'en_options': {1: 'Urban', 2: 'Rural'}, 'zh_options': {1: '城镇', 2: '农村'}},
    '@23、父母文化程度—父亲': {'en': "Father's education", 'zh': '父亲文化程度', 'type': 'select',
        'en_options': {1: 'Primary', 2: 'Junior high', 3: 'Senior high/Vocational', 4: 'Associate',
                    5: "Bachelor's", 6: "Master's+", 7: 'Other'},
        'zh_options': {1: '小学及以下', 2: '初中', 3: '高中/中专', 4: '大专',
                    5: '本科', 6: '硕士及以上', 7: '其他'}},
    '@23、母亲的文化程度': {'en': "Mother's education", 'zh': '母亲文化程度', 'type': 'select',
        'en_options': {1: 'Primary', 2: 'Junior high', 3: 'Senior high/Vocational', 4: 'Associate',
                    5: "Bachelor's", 6: "Master's+"},
        'zh_options': {1: '小学及以下', 2: '初中', 3: '高中/中专', 4: '大专',
                    5: '本科', 6: '硕士及以上'}},
    'JJ34、学校性质': {'en': 'School type', 'zh': '学校性质', 'type': 'select',
        'en_options': {1: 'Key public', 2: 'Ordinary public', 3: 'Key private', 4: 'Ordinary private',
                    5: 'Vocational', 6: 'International', 7: 'Special education', 8: 'Technical',
                    9: 'Other', 10: 'Boarding', 11: 'Art school', 12: 'Sports school',
                    13: 'Correctional', 14: 'Home-school'},
        'zh_options': {1: '重点公立', 2: '普通公立', 3: '重点私立', 4: '普通私立',
                    5: '职业高中', 6: '国际学校', 7: '特殊教育', 8: '技校',
                    9: '其他', 10: '寄宿制', 11: '艺术学校', 12: '体育学校',
                    13: '工读学校', 14: '在家上学'}},
    'JJ94、在过去一年里，你有没有遇到哪些重要的生': {'en': 'Important life events (past year)', 'zh': '过去一年重要生活事件', 'type': 'select',
        'en_options': {1: 'Yes', 2: 'No'}, 'zh_options': {1: '有', 2: '无'}},
    '@49、既往被确诊的精神障碍': {'en': 'Prior diagnosed mental disorder', 'zh': '既往精神障碍诊断', 'type': 'select',
        'en_options': {1: 'No', 2: 'Yes'}, 'zh_options': {1: '无', 2: '有'}},
    'JJ65、是否吸烟': {'en': 'Smoking', 'zh': '吸烟', 'type': 'select',
        'en_options': {1: 'Yes', 2: 'No', 3: 'Sometimes'}, 'zh_options': {1: '是', 2: '否', 3: '偶尔'}},
    'JJ84、您通常每周有多少天做这些活动至少十分钟': {'en': 'Physical activity (weekly)', 'zh': '每周运动≥10分钟', 'type': 'select',
        'en_options': {0: 'No', 1: 'Yes'}, 'zh_options': {0: '无', 1: '有'}},
    'JJ86、B、下面请回忆一下您通常每周做的中等强度': {'en': 'Moderate activity', 'zh': '中等强度活动', 'type': 'select',
        'en_options': {1: 'Yes', 2: 'No'}, 'zh_options': {1: '有', 2: '无'}},
    'JJ89、C、下面回忆一下您通常每周走路花了多少时': {'en': 'Walking time', 'zh': '步行时间', 'type': 'select',
        'en_options': {1: 'Yes', 2: 'No'}, 'zh_options': {1: '有', 2: '无'}},
    'JJ132、第一次自伤是几岁': {'en': 'First NSSI age', 'zh': '首次自伤年龄', 'type': 'slider', 'min': 3, 'max': 18, 'step': 1},
    # NSSI 总况（新增）
    '累计伤害自己的方式': {'en': 'Total NSSI methods', 'zh': '累计自伤方式数', 'type': 'slider', 'min': 1, 'max': 11, 'step': 1},
    '多少次割伤自己': {'en': 'Cutting frequency', 'zh': '割伤次数等级', 'type': 'slider', 'min': 1, 'max': 11, 'step': 1},
}

# ============================================================
# 加载模型 & SHAP（XGBoost TreeExplainer）
# ============================================================
@st.cache_resource
def load_model_and_explainer():
    model = joblib.load(MODEL_PATH)
    explainer = shap.TreeExplainer(model.named_steps['clf'])
    return model, explainer

model, shap_explainer = load_model_and_explainer()


def show_feature_importance():
    """显示 XGBoost 特征重要性"""
    L = st.session_state.lang
    imp = model.named_steps['clf'].feature_importances_
    df = pd.DataFrame({
        _t('Feature','特征'): [FEATURE_META[f][L] for f in FEATURES_ORDER],
        _t('Importance','重要性'): imp,
    }).sort_values(_t('Importance','重要性'), ascending=False)
    st.dataframe(df, hide_index=True, use_container_width=True)


# ============================================================
# CSS 样式 - 专业仪表盘风格
# ============================================================
st.markdown("""
<style>
    /* 整体布局 */
    .block-container { padding-top: 0.5rem; padding-bottom: 0; max-width: 98%; }
    .main-header {
        background: linear-gradient(135deg, #6B7F92 0%, #8FA3B5 100%);
        padding: 20px 24px; border-radius: 14px; margin-bottom: 16px;
        color: white; box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        text-align: center;
    }
    .main-header h1 { margin:0; font-size:28px; font-weight:700; letter-spacing: 1px; }
    .main-header p { margin:4px 0 0 0; font-size:13px; opacity:0.85; }

    /* 卡片容器 */
    .card {
        background: white; border-radius: 12px; padding: 12px 14px;
        box-shadow: 0 1px 4px rgba(0,0,0,0.06); margin-bottom: 10px;
        border: 1px solid #EDE8E0;
    }
    .card-title {
        font-size: 13px; font-weight: 700; color: #6B7F92;
        padding-bottom: 4px; border-bottom: 2px solid #E8E0D8;
        margin-bottom: 8px; display: flex; align-items: center; gap: 6px;
    }
    .card-title span { font-size: 11px; font-weight: 400; color: #AAA; margin-left: auto; }

    /* 风险结果卡片 */
    .risk-low, .risk-mid, .risk-high {
        border-radius: 14px; padding: 16px; text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06); margin-bottom: 12px;
    }
    .risk-low { background: linear-gradient(135deg, #D4E8CA, #E8F0E0); color: #2C5A2C; }
    .risk-mid { background: linear-gradient(135deg, #F0E4D0, #F5EDE0); color: #6B5A3A; }
    .risk-high { background: linear-gradient(135deg, #E8CCCC, #F0E0E0); color: #6B2C2C; }
    .risk-value { font-size: 42px; font-weight: 800; line-height: 1.1; }
    .risk-label { font-size: 17px; font-weight: 600; margin-top: 4px; }
    .risk-desc { font-size: 12px; margin-top: 4px; opacity: 0.8; }

    /* 按钮 */
    div.stButton > button {
        background: linear-gradient(135deg, #6B7F92, #8FA3B5) !important;
        color: white !important; font-weight: 600 !important; font-size: 15px !important;
        border: none !important; border-radius: 10px !important;
        padding: 10px 24px !important; height: auto !important;
        box-shadow: 0 2px 6px rgba(107,127,146,0.3) !important;
        letter-spacing: 0.5px;
    }
    div.stButton > button:hover {
        background: linear-gradient(135deg, #5A6E80, #7A8FA0) !important;
        box-shadow: 0 3px 10px rgba(107,127,146,0.4) !important;
    }

    /* 输入字段标签 */
    div.stSlider label, div.stSelectbox label {
        font-size: 12px !important; font-weight: 500 !important;
        color: #555 !important; margin-bottom: -2px !important;
    }
    div.stSlider, div.stSelectbox { padding-bottom: 2px !important; }

    /* SHAP 图容器 */
    .shap-container { background: white; border-radius: 12px; padding: 8px;
        box-shadow: 0 1px 4px rgba(0,0,0,0.06); border: 1px solid #EDE8E0; }

    /* 输入摘要折叠 */
    .streamlit-expanderHeader { font-size: 13px; font-weight: 600; color: #888; }

    /* 空状态提示 */
    .empty-state {
        display: flex; flex-direction: column; align-items: center;
        justify-content: center; height: 500px; color: #C4BBB3;
        background: white; border-radius: 14px;
        box-shadow: 0 1px 4px rgba(0,0,0,0.06); border: 1px solid #EDE8E0;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# 语言选择
# ============================================================
if 'lang' not in st.session_state:
    st.session_state.lang = 'en'

lang_opts = {'en': 'English', 'zh': '中文'}
lang = st.session_state.lang

# ============================================================
# 标题（双语）
# ============================================================
L_title = st.session_state.lang
_t_title = lambda en, zh: en if L_title == 'en' else zh
st.markdown(f"""
<div class="main-header">
    <h1>🧠 {_t_title('NSSI Adolescent Depression Risk Calculator', 'NSSI 青少年抑郁风险预测')}</h1>
    <p>{_t_title('XGBoost (29 features) · PHQ-9 ≥ 15 prediction · Internal AUC=0.897 · External AUC=0.878 · SHAP explainable',
                 'XGBoost (29个特征) · PHQ-9 ≥ 15 预测 · 内部验证 AUC=0.897 · 外部验证 AUC=0.878 · SHAP 可解释')}</p>
</div>
""", unsafe_allow_html=True)

# 语言切换（居中，显眼位置）
lang_row = st.columns([0.4, 0.2, 0.4])
with lang_row[1]:
    sel_lang = st.selectbox("", options=['English', '中文'], index=0 if lang == 'en' else 1,
                           label_visibility='collapsed', key='lang_selector')
    if sel_lang == 'English' and lang != 'en':
        st.session_state.lang = 'en'
        st.rerun()
    elif sel_lang == '中文' and lang != 'zh':
        st.session_state.lang = 'zh'
        st.rerun()

# ============================================================
# 左右分栏
# ============================================================
left, right = st.columns([2, 8])

user_input = {}

# ==================== 左侧：输入 ====================
with left:
    L = st.session_state.lang  # 'en' or 'zh'
    _t = lambda en, zh: en if L == 'en' else zh

    st.markdown(f'<div class="card"><div class="card-title">{_t("📝 Input Variables","📝 输入变量")} <span>{_t("29 features","29个特征")}</span></div>', unsafe_allow_html=True)

    feature_groups_en = [
        ('👤 Demographics', ['JJ4、年龄（单位：岁）', '@5、性别', '@6、受教育总年限（年）',
                             '@7、民族', '@10、居住地', '@11、家庭年收入']),
        ('👪 Family', ['JJ19、是否独生子女', 'JJ22、是否感到父母有所偏爱',
                       'JJ24、父母婚姻状态', '@23、父母文化程度—父亲', '@23、母亲的文化程度',
                       '@62、精神障碍家族史']),
        ('🧠 Mental Health', ['gad7_0_21', 'JJ96、消极想法及行为',
                              '@38、是否有躯体疾病', '@49、既往被确诊的精神障碍',
                              'JJ65、是否吸烟', 'JJ94、在过去一年里，你有没有遇到哪些重要的生']),
        ('🏫 School & Lifestyle', ['JJ32、你感觉学业压力如何',
                                   'JJ33、你有多在乎老师同学的评价—老师', 'JJ33、同学',
                                   'JJ37、你觉得学校的教育方式对你的情绪影响',
                                   'JJ34、学校性质',
                                   'JJ84、您通常每周有多少天做这些活动至少十分钟',
                                   'JJ86、B、下面请回忆一下您通常每周做的中等强度',
                                   'JJ89、C、下面回忆一下您通常每周走路花了多少时',
                                   'JJ132、第一次自伤是几岁',
                                   '累计伤害自己的方式', '多少次割伤自己']),
    ]
    feature_groups_zh = [
        ('👤 人口学', ['JJ4、年龄（单位：岁）', '@5、性别', '@6、受教育总年限（年）',
                      '@7、民族', '@10、居住地', '@11、家庭年收入']),
        ('👪 家庭', ['JJ19、是否独生子女', 'JJ22、是否感到父母有所偏爱',
                    'JJ24、父母婚姻状态', '@23、父母文化程度—父亲', '@23、母亲的文化程度',
                    '@62、精神障碍家族史']),
        ('🧠 心理健康', ['gad7_0_21', 'JJ96、消极想法及行为',
                       '@38、是否有躯体疾病', '@49、既往被确诊的精神障碍',
                       'JJ65、是否吸烟', 'JJ94、在过去一年里，你有没有遇到哪些重要的生']),
        ('🏫 学校与生活', ['JJ32、你感觉学业压力如何',
                        'JJ33、你有多在乎老师同学的评价—老师', 'JJ33、同学',
                        'JJ37、你觉得学校的教育方式对你的情绪影响',
                        'JJ34、学校性质',
                        'JJ84、您通常每周有多少天做这些活动至少十分钟',
                        'JJ86、B、下面请回忆一下您通常每周做的中等强度',
                        'JJ89、C、下面回忆一下您通常每周走路花了多少时',
                        'JJ132、第一次自伤是几岁',
                        '累计伤害自己的方式', '多少次割伤自己']),
    ]
    feature_groups = feature_groups_en if L == 'en' else feature_groups_zh

    for group_label, feats in feature_groups:
        st.markdown(f'<p style="font-size:13px;font-weight:700;color:#888;margin:6px 0 2px 0">{group_label}</p>',
                   unsafe_allow_html=True)
        for feat in feats:
            meta = FEATURE_META[feat]
            name = meta[L]  # 'en' or 'zh'
            if meta['type'] == 'slider':
                user_input[feat] = st.slider(
                    name, min_value=meta['min'], max_value=meta['max'],
                    value=(meta['min'] + meta['max']) // 2,
                    step=meta['step'], key=f's_{L}_{feat}'
                )
            else:
                opt_key = f'{L}_options'
                opt_map = meta[opt_key]
                codes = list(opt_map.keys())
                labels = list(opt_map.values())
                sel = st.selectbox(name, options=labels, index=0, key=f'c_{L}_{feat}')
                user_input[feat] = codes[labels.index(sel)]

    calc_btn = st.button(_t("🎯 Calculate Risk", "🎯 计算风险"), type="primary", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# ==================== 右侧：结果 ====================
with right:
    L = st.session_state.lang
    _t = lambda en, zh: en if L == 'en' else zh

    if calc_btn:
        X = pd.DataFrame([user_input], columns=FEATURES_ORDER)
        prob = float(model.predict_proba(X)[0, 1])

        if prob < 0.30:
            css = 'risk-low'
            lvl = _t('🟢 Low Risk', '🟢 低风险')
            desc = _t('Maintain current mental health practices', '建议保持当前良好状态')
        elif prob < 0.70:
            css = 'risk-mid'
            lvl = _t('🟡 Amber Advisory', '🟡 中风险')
            desc = _t('Schedule consultation within 2 weeks', '建议2周内进行心理咨询')
        else:
            css = 'risk-high'
            lvl = _t('🔴 Red Alert', '🔴 高风险')
            desc = _t('Seek immediate psychiatric consultation', '建议立即精神科会诊')

        st.markdown(f'<div class="{css}"><div class="risk-value">{prob:.1%}</div>'
                    f'<div class="risk-label">{lvl}</div><div class="risk-desc">{desc}</div></div>',
                    unsafe_allow_html=True)

        # SHAP 瀑布图
        st.markdown(f'<div class="card shap-container">'
                    f'<div class="card-title">{_t("📊 SHAP Waterfall · Feature Contributions","📊 SHAP 瀑布图 · 特征贡献")}</div>',
                    unsafe_allow_html=True)

        try:
            X_t = model.named_steps['prep'].transform(X)
            sv = shap_explainer.shap_values(X_t)
            ev = float(shap_explainer.expected_value)

            try:
                fnames = model.named_steps['prep'].get_feature_names_out()
            except:
                fnames = [f'F{i}' for i in range(len(sv[0]))]

            n_show = min(15, len(sv[0]))
            idx = np.argsort(np.abs(sv[0]))[::-1][:n_show]

            enames = []
            for fn in fnames[idx]:
                found = False
                for ok, meta in FEATURE_META.items():
                    if ok in fn:
                        enames.append(meta[L])
                        found = True
                        break
                if not found:
                    enames.append(fn)

            svals = sv[0][idx]
            colors = ['#8FAAB5' if v >= 0 else '#C4A9A9' for v in svals]

            fig, ax = plt.subplots(figsize=(9, max(3.8, n_show * 0.4)))
            yp = np.arange(len(svals))
            ax.barh(yp, svals, color=colors, edgecolor='white', linewidth=0.6, height=0.65)

            for i, (v, nm) in enumerate(zip(svals, enames)):
                lbl = f'{v:+.4f}'
                if v >= 0:
                    ax.text(v + 0.003, i, lbl, va='center', fontsize=7.5, fontweight='bold', color='#3A5A3A')
                else:
                    ax.text(v - 0.003, i, lbl, va='center', ha='right', fontsize=7.5, fontweight='bold', color='#5A3A3A')

            ax.axvline(0, color='#666', linewidth=1.2)
            ax.set_yticks(yp)
            ax.set_yticklabels(enames, fontsize=8.5)
            ax.set_xlabel(_t('SHAP value (→ higher risk)', 'SHAP值 (→ 风险越高)'), fontsize=9, color='#666')
            ax.tick_params(colors='#888', labelsize=8)
            for spine in ax.spines.values():
                spine.set_color('#E0D8D0')

            ax.legend(
                [Patch(facecolor='#8FAAB5'), Patch(facecolor='#C4A9A9')],
                [_t('↑ Increases risk', '↑ 增加风险'), _t('↓ Decreases risk', '↓ 降低风险')],
                loc='lower right', fontsize=8, ncol=2,
                framealpha=0.9, edgecolor='#DDD'
            )
            ax.set_title(_t(f'Base risk: {ev:.3f}  →  Prediction: {prob:.1%}',
                           f'基准风险: {ev:.3f}  →  预测: {prob:.1%}'),
                        fontsize=11, fontweight='bold', color='#3A3A3A', pad=8)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
        except Exception as e:
            st.warning(_t('SHAP unavailable, showing feature importance.', 'SHAP不可用，显示特征重要性。'))
            show_feature_importance()

        st.markdown('</div>', unsafe_allow_html=True)

        # 输入摘要
        with st.expander(_t("📋 Input Summary", "📋 输入摘要")):
            summary = []
            for feat in FEATURES_ORDER:
                meta = FEATURE_META[feat]
                val = user_input[feat]
                if meta['type'] == 'select':
                    opt_key = f'{L}_options'
                    val_display = meta[opt_key].get(val, str(val))
                else:
                    val_display = str(val)
                summary.append({'Feature': meta[L], 'Value': val_display})
            st.dataframe(pd.DataFrame(summary), hide_index=True, use_container_width=True)

        st.caption(_t('⚠️ For screening only. Not for clinical diagnosis.',
                     '⚠️ 仅用于筛查，不能替代临床诊断。'))
    else:
        st.markdown(f"""
        <div class="empty-state">
            <div style="font-size:64px;margin-bottom:12px">🧠</div>
            <div style="font-size:20px;font-weight:600;color:#A89B8A">{_t("Awaiting Input","等待输入")}</div>
            <div style="font-size:14px;color:#C4BBB3;margin-top:6px">{_t("Enter variables on the left and click Calculate","请在左侧输入变量后点击计算")}</div>
        </div>
        """, unsafe_allow_html=True)
