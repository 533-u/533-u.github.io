"""
任務B：用 Python 重算 JASP 的獨立樣本 t 檢定（請在自己的電腦執行）

研究問題：男性和女性對「如有需要，可以將工作相關內容直接詢問 AI。」的同意程度，平均是否有差異？
- 分組變項 q0002：1=生理男、2=生理女
- 態度變項 q0031_0006：1=非常不同意、2=不同意、3=同意、4=非常同意
- 雙尾檢定，顯著水準 0.05，不重新編碼；任一題遺漏者不納入

使用方式：把 JASP 匯出的 CSV 命名為 data.csv，和本程式放在同一個資料夾，再執行
    py taskb.py
只使用 Python 內建功能，不必安裝任何套件。
本程式只輸出彙整結果（螢幕與 result_python.txt），不會輸出個別作答，也不會連線上傳資料。
"""
import csv
import math
from pathlib import Path
from statistics import fmean, variance

HERE = Path(__file__).resolve().parent
GROUP, Y = "q0002", "q0031_0006"
GROUP_CODE = {"生理男": 1, "生理女": 2}
Y_CODE = {"非常不同意": 1, "不同意": 2, "同意": 3, "非常同意": 4}
ALPHA = 0.05


# ---------- t 分配（用不完全 beta 函數計算） ----------
def inc_beta(a, b, x):
    """正則化不完全 beta 函數 I_x(a, b)，以連分數計算。"""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    if x > (a + 1) / (a + b + 2):
        return 1 - inc_beta(b, a, 1 - x)
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                     + a * math.log(x) + b * math.log(1 - x)) / a
    tiny = 1e-300
    c, d = 1.0, 1 - (a + b) * x / (a + 1)
    d = 1 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 10000):
        for num in (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
                    -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))):
            d = 1 + num * d
            d = 1 / (d if abs(d) > tiny else tiny)
            c = 1 + num / c
            c = c if abs(c) > tiny else tiny
            h *= c * d
        if abs(c * d - 1) < 1e-15:
            break
    return front * h


def p_two_sided(t, df):
    return inc_beta(df / 2, 0.5, df / (df + t * t))


def t_critical(df, alpha=ALPHA):
    lo, hi = 0.0, 1000.0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if p_two_sided(mid, df) > alpha else (lo, mid)
    return (lo + hi) / 2


# ---------- 讀資料 ----------
def to_number(text, code):
    """CSV 裡不論是數字或選項文字，都轉成編碼數字；其他內容視為遺漏值。"""
    text = (text or "").strip()
    if text in code:
        return code[text]
    try:
        value = float(text)
    except ValueError:
        return None
    return int(value) if value in code.values() else None


def read_rows(path):
    for enc in ("utf-8-sig", "cp950"):
        try:
            content = path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
        header = content.split("\n", 1)[0]
        delim = max(",;\t", key=header.count)
        reader = csv.DictReader(content.splitlines(keepends=True), delimiter=delim)
        reader.fieldnames = [(c or "").strip() for c in reader.fieldnames or []]
        return reader.fieldnames, list(reader)
    raise SystemExit("讀不懂 CSV 的文字編碼，請重新從 JASP 匯出。")


def pooled(x, y):
    """回傳 Student t 的 t 值、自由度、標準誤、合併標準差。"""
    n1, n2 = len(x), len(y)
    sp = math.sqrt(((n1 - 1) * variance(x) + (n2 - 1) * variance(y)) / (n1 + n2 - 2))
    se = sp * math.sqrt(1 / n1 + 1 / n2)
    return (fmean(x) - fmean(y)) / se, n1 + n2 - 2, se, sp


path = HERE / "data.csv"
if not path.exists():
    raise SystemExit(f"找不到 data.csv，請把它放到這個資料夾：{HERE}")
fields, rows = read_rows(path)
for name in (GROUP, Y):
    if name not in fields:
        raise SystemExit(f"CSV 裡找不到欄位 {name}，請確認匯出的是原始資料。")

pairs = [(to_number(r[GROUP], GROUP_CODE), to_number(r[Y], Y_CODE)) for r in rows]
valid = [(g, y) for g, y in pairs if g is not None and y is not None]
m = [y for g, y in valid if g == 1]
f = [y for g, y in valid if g == 2]
if min(len(m), len(f)) < 2:
    raise SystemExit("有效資料不足，請確認 CSV 內容與變項編碼。")
n1, n2 = len(m), len(f)
v1, v2 = variance(m), variance(f)
diff = fmean(m) - fmean(f)

# ---------- 描述統計 ----------
out = [f"總筆數 {len(pairs)}，有效 {len(valid)}，排除（遺漏或無法辨識）{len(pairs) - len(valid)}", "",
       "[描述統計]"]
for name, x in (("生理男", m), ("生理女", f)):
    s = math.sqrt(variance(x))
    out.append(f"{name}: N = {len(x)}, 平均數 = {fmean(x):.4f}, 標準差 = {s:.4f}, "
               f"標準誤 = {s / math.sqrt(len(x)):.4f}")

out += ["", "[各選項次數（組內百分比）]"]
for label, k in Y_CODE.items():
    a, b = m.count(k), f.count(k)
    out.append(f"{k} {label}: 生理男 {a} ({a / n1:.1%}), 生理女 {b} ({b / n2:.1%})")

# ---------- Levene 檢定（以平均數為中心；兩組時 F = t²） ----------
t_lev, df_lev, _, _ = pooled([abs(x - fmean(m)) for x in m], [abs(x - fmean(f)) for x in f])
out += ["", "[Levene 變異數同質性檢定]",
        f"F = {t_lev ** 2:.4f}, df1 = 1, df2 = {df_lev}, p = {p_two_sided(t_lev, df_lev):.6f}"]

# ---------- t 檢定 ----------
t_s, df_s, se_s, sp = pooled(m, f)
se_w = math.sqrt(v1 / n1 + v2 / n2)
df_w = se_w ** 4 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
out += ["", "[獨立樣本 t 檢定：男 - 女，雙尾]"]
for name, t, df, se, sd in (("Student", t_s, df_s, se_s, sp),
                            ("Welch", diff / se_w, df_w, se_w, math.sqrt((v1 + v2) / 2))):
    h = t_critical(df) * se
    out += [f"{name}: t = {t:.4f}, df = {df:.4f}, p = {p_two_sided(t, df):.6f}",
            f"    平均差 = {diff:.4f}, 標準誤 = {se:.4f}, "
            f"95% CI = [{diff - h:.4f}, {diff + h:.4f}], Cohen's d = {diff / sd:.4f}"]

text = "\n".join(out)
print(text)
(HERE / "result_python.txt").write_text(text, encoding="utf-8-sig")
print("\n完成：結果已存成 result_python.txt")
