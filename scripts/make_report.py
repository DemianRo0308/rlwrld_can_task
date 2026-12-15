"""report.pdf 생성 (A4 2쪽). 표의 숫자는 results/eval_*.json, demo_metrics.csv에서 읽는다."""
import csv
import json
import math
import statistics
import os
from collections import Counter

from reportlab.lib import colors
from reportlab.lib.fonts import addMapping
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))
R = f"{ROOT}/results"
FONT = "/Library/Fonts/Arial Unicode.ttf"   # macOS 한글 폰트
pdfmetrics.registerFont(TTFont("K", FONT))
for b in (0, 1):
    for i in (0, 1):
        addMapping("K", b, i, "K")

ACC = colors.HexColor("#1F3A5F")
H1 = ParagraphStyle("h1", fontName="K", fontSize=13.5, leading=17, textColor=ACC)
SUB = ParagraphStyle("sub", fontName="K", fontSize=7.8, leading=10, textColor=colors.HexColor("#555555"), spaceAfter=3)
H2 = ParagraphStyle("h2", fontName="K", fontSize=10.2, leading=13, textColor=ACC, spaceBefore=5, spaceAfter=2)
P = ParagraphStyle("p", fontName="K", fontSize=8.3, leading=11.3, spaceAfter=1.5)
BL = ParagraphStyle("b", parent=P, leftIndent=9, bulletIndent=1)
CAP = ParagraphStyle("cap", fontName="K", fontSize=7.3, leading=9.3, textColor=colors.HexColor("#444444"), spaceAfter=2)
CELL = ParagraphStyle("c", fontName="K", fontSize=7.6, leading=9.6)
W = A4[0] - 28 * mm


def ev(name):
    return json.load(open(f"{R}/eval_{name}.json"))


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return round(100 * (c - h)), round(100 * (c + h))


def row(name, label):
    s = ev(name)
    eps = s["episodes"]
    fg = sorted(e["first_grasp"] for e in eps if e["first_grasp"] >= 0)
    st = sorted(e["steps"] for e in eps if e["success"])
    lo, hi = wilson(s["success"], s["n"])
    o = s["outcomes"]
    return [label, f"{s['success']}/{s['n']}", f"{lo}–{hi}%", o["no_grasp"], o["dropped"], o["timeout_holding"],
            int(statistics.median(fg)), int(statistics.median(st))]


def paired(a, b):
    A = {e["episode"]: e["success"] for e in ev(a)["episodes"]}
    B = {e["episode"]: e["success"] for e in ev(b)["episodes"]}
    return sum(A[i] and not B[i] for i in A), sum(B[i] and not A[i] for i in A)


def tbl(data, widths):
    t = Table([[Paragraph(str(c), CELL) for c in r] for r in data], colWidths=widths)
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#BBBBBB")),
                           ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EEF2F7")),
                           ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]))
    return t


def img(path, width):
    from reportlab.lib.utils import ImageReader
    w, h = ImageReader(path).getSize()
    return Image(path, width=width, height=width * h / w)


HEAD = ["정책", "성공", "95% 구간", "잡기 실패", "떨어뜨림", "쥔 채 시간초과", "첫 잡기(스텝, 중앙값)", "성공까지(스텝, 중앙값)"]
CW = [32 * mm, 15 * mm, 18 * mm, 16 * mm, 16 * mm, 20 * mm, 24 * mm, 24 * mm]


def build(text):
    # 1단계 통계
    d = list(csv.DictReader(open(f"{R}/demo_metrics.csv")))
    sel = [r for r in d if r["in_path_top100"] == "1"]
    rnd = [r for r in d if r["in_random100"] == "1"]
    cnt = lambda x: Counter(r["skill"] for r in x)
    regrasp = lambda x: sum(int(r["gripper_closes"]) > 1 for r in x)
    cs, cr = cnt(sel), cnt(rnd)
    s1 = tbl([["", "better", "okay", "worse", "다시 잡은 시연(닫기 2회 이상)"],
              ["선정 100", cs["better"], cs["okay"], cs["worse"], regrasp(sel)],
              ["무작위 100", cr["better"], cr["okay"], cr["worse"], regrasp(rnd)],
              ["전체 300", 100, 100, 100, regrasp(d)]], [30 * mm, 18 * mm, 18 * mm, 18 * mm, 45 * mm])

    t2 = tbl([HEAD, row("selected", "선정 100"), row("random", "무작위 100")], CW)
    t3 = tbl([HEAD, row("selected", "기본 (시드 A)"), row("selected_s2", "기본 (시드 B)"),
              row("selected_delay", "1스텝 지연 (시드 A)"), row("selected_delay_s2", "1스텝 지연 (시드 B)")], CW)

    story = [Paragraph("Can MH: 궤적 기준 시연 선정과 한 스텝 지연", H1),
             Paragraph(text["sub"], SUB)]
    story += [Paragraph("1단계. 시연 100개 선정", H2)] + [Paragraph(t, BL if t.startswith("•") else P) for t in text["s1"]]
    story += [s1, Spacer(1, 2), img(f"{R}/traj_demo_67_demo_15.png", W), Paragraph(text["fig1"], CAP)]
    story += [Paragraph("2단계. 선정 100개 vs 무작위 100개", H2), Paragraph(text["s2_setup"], P), t2, Spacer(1, 2)]
    story += [Paragraph(t, BL if t.startswith("•") else P) for t in text["s2"]]
    story += [PageBreak(), Paragraph("3단계. 한 스텝 지연", H2)]
    story += [Paragraph(t, BL if t.startswith("•") else P) for t in text["s3a"]]
    story += [t3, Spacer(1, 2)] + [Paragraph(t, BL if t.startswith("•") else P) for t in text["s3b"]]
    story += [img(f"{R}/pair_ep6.png", W), img(f"{R}/pair_ep6_frames.png", W * 0.5), Paragraph(text["fig2"], CAP)]
    story += [Paragraph(t, BL if t.startswith("•") else P) for t in text["s3c"]]
    story += [Paragraph("개선 제안 (계획만)", H2)] + [Paragraph(t, BL if t.startswith("•") else P) for t in text["imp"]]

    doc = SimpleDocTemplate(f"{ROOT}/report.pdf", pagesize=A4, leftMargin=14 * mm, rightMargin=14 * mm,
                            topMargin=11 * mm, bottomMargin=10 * mm, title="Can MH report")
    doc.build(story)


TEXT = dict(
    sub="robomimic Can, Multi-Human low_dim (300 시연) · BC-RNN (robomimic 0.5.0) · robosuite 1.5.1 · 평가: 같은 초기 상태 100개, 최대 400스텝(20초) "
        "· 코드·재현 명령·시드·버전: <b>github.com/DemianRo0308/rlwrld_can_task</b> (README)",
    s1=[
        "<b>기준: 손끝(eef) 총 이동거리</b> = 인접 스텝 간 손끝 위치 차이의 합. 짧은 순으로 100개(≤ 1.11 m)를 골랐다. "
        "숙련도 라벨과 시연 번호는 선정에 쓰지 않았고, 선정 후 확인용으로만 열었다.",
        "<b>이유:</b> 모든 시연은 같은 캔을 같은 칸으로 옮긴다. 그래서 경로가 길다는 것은 헤매기, 다시 잡기, 불필요한 들어 올림을 뜻한다. "
        "BC는 시연의 망설임까지 따라 하므로 곧은 시연이 더 일관된 행동을 가르칠 것이라 봤다. "
        "시간(스텝 수) 대신 거리를 쓴 것은 '느리지만 정확한' 조작과 '헤매는' 조작을 구분하기 위해서다.",
        "<b>사례 demo_67:</b> 0.95 m라서 기준대로 선정됐다(기준과 일치). 그러나 라벨은 worse이고 304스텝으로 느리다. "
        "그림을 보면 거의 들지 않고 곧게, 천천히 옮긴다. 이 기준은 '느림'은 걸러내지 않는다. "
        "반대로 demo_15(better, 146스텝)는 캔을 약 15 cm 높이 들어 옮겨서 1.48 m가 되어 탈락했다.",
        "<b>선정 결과:</b> better 48 / okay 31 / worse 21. 숙련도만으로 설명되지 않는 움직임:",
        "• 선정된 worse 21개는 느리지만 곧은 시연이다(중앙값 216스텝, 0.09 m/s, 들어 올림 2 cm).",
        "• 탈락한 better 52개는 빠르지만 더 크게 움직인다(선정된 better 대비 속도 0.168 vs 0.147 m/s, 들어 올림 6.9 vs 5.2 cm). "
        "같은 숙련도 안에서도 운영자의 동작 스타일 차이가 크다.",
        "• 다시 잡은 시연(닫기 2회 이상)은 선정 100개 중 0개다(전체 29, 무작위 9). 기준이 재잡기를 확실히 걸러냈다.",
    ],
    fig1="그림 1. demo_67(선정, worse)과 demo_15(탈락, better). 왼쪽부터 위에서 본 경로, 높이, 속도(음영 = 그리퍼 닫힘).",
    s2_setup="같은 BC-RNN(LSTM 2×400, 시퀀스 10, GMM 5), 학습 시드 1, 4만 업데이트(400 epoch × 100). 데이터 목록만 다르다. "
             "두 정책 모두 같은 초기 상태 100개에서, 에피소드 i마다 같은 샘플링 시드(1000+i)로 평가했다.",
    s2=[
        "<b>해석:</b> 성공률은 사실상 같다(64 vs 62). 같은 초기 상태끼리 짝지으면 선정 쪽만 성공 21, 무작위 쪽만 성공 19다. "
        "차이는 속도에 있다. 선정 정책은 첫 잡기가 8스텝, 성공까지 18스텝(약 1초) 빠르다. "
        "'곧은 시연'은 더 빠른 정책을 만들었지만, 성공 여부를 가르는 실패(주로 잡기 실패)는 줄이지 못했다. "
        "실패 대부분이 잡기 구간이라는 점은 두 정책이 같다.",
        "<b>불확실한 점:</b> 학습 시드가 하나뿐이다. 성공률 95% 구간이 ±9%p라 2%p 차이는 구분할 수 없다. "
        "또 두 목록은 41개가 겹친다. 시드 3개 이상으로 다시 학습해야 '차이 없음'을 말할 수 있다.",
    ],
    s3a=[
        "<b>실험 전 예측(notes/step3_prediction.md):</b> 잡기 구간이 가장 크게 영향받을 것이다. "
        "접근은 큰 움직임이라 0.05초 늦어도 다음 관측에서 보정되고, 놓기는 칸이 넓어 여유가 있다. "
        "반면 잡기는 '닫기'가 한 스텝 늦게 적용되어, 정렬이 끝난 뒤 팔이 움직이는 중에 닫힐 수 있다고 봤다.",
        "<b>설정:</b> 매 스텝 정책이 낸 액션을 버퍼에 넣고, 환경에는 직전 스텝 액션을 적용한다. "
        "에피소드 시작 시 버퍼 = [0,0,0,0,0,0,−1](정지, 그리퍼 열림)이고, 첫 스텝에 이것이 적용된다. "
        "1단계 정책(선정 100)을 기본/지연 환경에서 같은 초기 상태 100개로 평가했다. "
        "결과가 의외여서 샘플링 시드를 바꿔(A = 1000+i, B = 2000+i) 한 번 더 돌렸다.",
    ],
    s3b=[
        "<b>결과:</b> 시드 A에서는 지연 쪽이 오히려 8개 많았다(72 vs 64). 그러나 시드만 바꾼 기본끼리도 3개 차이가 나고, "
        "한쪽만 성공한 초기 상태가 19개다. 시드 B에서는 지연 69 vs 기본 67로 차이가 2개다. "
        "합치면 141/200 vs 131/200으로, 한 스텝 지연은 이 정책의 성공률에 <b>측정 가능한 영향을 주지 않았다</b>. "
        "실패 유형도 지연 여부와 관계없이 잡기 실패가 가장 많고, 첫 잡기 시점의 중앙값도 같다.",
        "<b>예측 확인:</b> 집계로는 '잡기 구간이 가장 크게 영향받는다'는 예측이 맞지 않았다. 어느 구간에서도 뚜렷한 변화가 없다. "
        "다만 지연이 결과를 바꾼 개별 사례에서는 갈림길이 잡기였다(아래 #6). "
        "추정 이유: 20Hz에서 한 스텝 액션은 수 mm 이동이고, 정책의 그리퍼 명령은 원래 잡기 근처에서 열림/닫힘을 여러 번 오간다"
        "(에피소드당 평균 15~18회). 그래서 0.05초 밀려도 다음 관측에서 바로 다시 잡으러 간다. 사람 원격조작 시연 자체에도 지연이 있었을 수 있다.",
    ],
    fig2="그림 2. 초기 상태 #6, 기본(파랑) vs 1스텝 지연(빨강). 점선 = 손끝 위치가 처음 1 cm 이상 달라진 시점(1.2초). "
         "아래 장면: 위 = 기본, 아래 = 지연. 1.2초 / 3.4초(기본 첫 잡기) / 9.7초(지연 첫 잡기) / 마지막.",
    s3c=[
        "<b>롤아웃 한 쌍(#6):</b> 1.2초에 처음 갈라지지만 접근 중 1 cm 수준이라 곧 다시 붙는다. 실제 갈림길은 3.4~4초의 잡기다. "
        "기본은 캔을 쥐고 같이 올라간다. 지연은 그리퍼 명령이 열림/닫힘을 오가는 동안 손만 올라가고 캔은 바닥에 남는다(가운데 그림 빨간 점선). "
        "이후 다시 내려가 9.7초에 잡고 14.6초에 성공한다(기본 8.6초). 이 쌍에서는 예측대로 잡기 구간이 문제였지만, 실패가 아니라 6초 지연으로 나타났다.",
    ],
    imp=[
        "<b>제안:</b> 학습 데이터에서 관측 o<sub>t</sub>의 정답을 a<sub>t</sub> 대신 다음 액션 a<sub>t+1</sub>로 바꿔 학습한다. "
        "한 스텝 늦게 적용되는 환경에서는 '다음 액션'을 미리 내면 실제 적용 시점이 시연과 맞는다. "
        "<b>측정(한 문장):</b> 같은 초기 상태 100개 × 샘플링 시드 2개에서, 지연 환경의 성공 수와 "
        "'쥐지 않은 채 손이 3 cm 이상 올라간 횟수'(그림 2의 실패 장면)가 기존 정책보다 줄어드는지 본다.",
    ],
)


if __name__ == "__main__":
    pa, pb = paired("selected", "random")
    print("paired sel/rnd", pa, pb, "| base/delay", paired("selected", "selected_delay"),
          "| base A/base B", paired("selected", "selected_s2"), "| delay A/B", paired("selected_delay", "selected_delay_s2"))
    build(TEXT)
    print("wrote report.pdf")
