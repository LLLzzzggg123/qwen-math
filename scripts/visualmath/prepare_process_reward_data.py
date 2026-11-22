#!/usr/bin/env python3
"""64 Train / 32 Val的AI过程标注与原文验收；不读Test，不修改原数据。

可信条件逐图核对；规则模板明确限定在本题。公式在评分元数据中，绝不加入prompt。
以下是有限解法的检查点，不声称覆盖所有正确证明；默认human_reviewed=False。
"""
import hashlib
import html
import json
import sys
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
HERE=ROOT/'datasets/manifests/visualmath/process_reward_v2_20261105'
sys.path.insert(0,str(ROOT))
from src.visualmath.rewards.span_process import assess,expression,normalized


def write(path,value):
    """保存UTF-8 JSON，方便逐题查看。"""
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def rows(path,values):
    """固定顺序写JSONL。"""
    path.write_text(''.join(json.dumps(v,ensure_ascii=False)+'\n' for v in values))


def digest(path):
    """冻结原始数据、图片和奖励实现。"""
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def arithmetic(expr,rule,basis,parents=(),variants=()):
    """要求模型真的写出本题指定运算，任意同值算式或裸数字不得分。"""
    expression(expr)
    return dict(kind='arithmetic',expressions=[expr,*variants],expected_expression=expr,
        rule=rule,basis_regex=basis,parents=list(parents))


def equation(lhs,rhs,rule,basis,parents=(),variants=()):
    """明确题目建模关系；不由正确最终答案补齐该关系。"""
    expression(lhs);expression(rhs)
    return dict(kind='equation',lhs=[lhs,*variants],rhs=rhs,rule=rule,basis_regex=basis,parents=list(parents))


def quantity(entity,expr,rule,basis,parents=()):
    """保留实体身份；只有同一实体且前提/规则证据存在，才评价其数值。"""
    expression(expr)
    return dict(kind='quantity',entity_regex=entity,expected_expression=expr,rule=rule,
        basis_regex=basis,parents=list(parents),entities=[entity])


def annotations():
    """手写96题可信条件和关键推导；标注不是由模型答案自动猜出来的。"""
    D={}
    solve=r'solv|substitut|eliminat|therefore|thus|hence|gives|find|so\b|得|解'
    def add(i,premises,points,note=''):
        for j,p in enumerate(points):
            p.update(id=f's{j+1}',premise_ids=['given'],weight=1.)
        D[str(i)]=dict(trusted_premises=[dict(id='given',text=premises,source='image_or_original_question')],
            checkpoints=points,review_note=note or '原图条件、变量含义、运算及外层选项独立复核；只覆盖列出的合法路径。')
    A=arithmetic;Q=quantity;F=equation
    add(185,'5次独立投币，恰1/2次正面概率相同且非零，求恰3次概率既约分数分子分母和。',[
        F('1-p','2*p','二项概率相等约去非零因子',r'probab|coin|head|bias'),
        Q('p|h','1/3','解一元方程',solve,['s1']),
        A('10*(1/3)^3*(2/3)^2','二项分布恰3次',r'probab|three|3\b|head',['s2']),
        A('40+243','既约概率分子分母和',r'numerator|denominator|i\s*\+\s*j|sum',['s3'])])
    add(130,'3x−5y=−1.5；7x+2y=4.7；求(x,y)。',[
        F('41*x','20.5','第一式乘2加第二式乘5',r'add|eliminat|equation|solv'),
        Q('x','.5','解消元方程',solve,['s1']),Q('y','.6','回代原第二式',r'substitut|7x|7\s*\*\s*x|second',['s2'])])
    add(1013,'底数都是10，指数.5,.3,.2,.1,.9。',[
        A('.5+.3+.2+.1+.9','同底数乘法指数相加',r'exponent|power|10'),
        A('10^2','代入指数和',r'exponent|power|10',['s1'])])
    add(1294,'复数z的模为13，求z乘其共轭。',[
        A('13^2','共轭乘积等于模平方',r'conjugate|modulus|absolute|\|z\||overline')])
    add(63,'丢n只得1+…+n分；吃n只得10n分；n为正整数，求前者严格更大时的最小值。',[
        A('19+1','从严格界n>19取最小整数',r'n\s*>\s*19|greater than 19'),
        A('20*21/2','验证n20时丢的分数',r'drop|score|point',variants=['20*(20+1)/2'])])
    add(1040,'100名男性支持率60%，900名女性支持率80%。',[
        A('100*60/100','人数乘支持率',r'men|male',variants=['100*.6','100*3/5']),
        A('900*80/100','人数乘支持率',r'women|female',variants=['900*.8','900*4/5']),
        A('780/1000','总支持人数除总人数',r'780|total|overall',['s1','s2'])])
    for i,b,total in [(66,3,2),(1011,1,-1)]:
        add(i,f'三个复数和为{total}i，b={b}，求d+f。',[
            F('b+d+f',str(total),'取虚部',r'imaginary|imag|虚部'),
            Q(r'd\+f',f'{total}-{b}','代入b并移项',solve,['s1'])])
    for i,v,h,root in [(132,60,56,'7/4'),(17,80,36,'1/2')]:
        add(i,f'y=−16t²+{v}t，首次达到{h}英尺；取两个正根中较小者。',[
            F(f'-16*t^2+{v}*t',str(h),'将所求高度代入轨迹',r'height|set|equation|reach'),
            Q('t',root,'求根并选择首次时刻',r'first|smaller|earlier|minimum|earliest',['s1'])])
    add(1335,'a+sqrt(b)与其根式共轭和−4、积1。',[
        F('2*a','-4','共轭根式相加',r'conjugate|sum'),Q('a','-2','解和的方程',solve,['s1']),
        F('a^2-b','1','共轭根式相乘',r'product|conjugate'),Q('b','3','代入a求b',solve,['s2','s3']),
        A('-2+3','求a+b',r'a\s*\+\s*b|sum',['s2','s4'])])
    add(131,'26人均男或女，16人出席，所有男孩及一半女孩出席。',[
        F('g/2','10','总数减出席数等于半数女生',r'girl|attend|subtract',variants=['G/2']),
        Q('g|G','20','解女生人数',solve,['s1'])])
    add(7,'(12d+13+14d²)+(2d+1)=ad+b+cd²，求系数和。',[
        A('12+2','合并d系数',r'coefficient|term|d'),A('13+1','合并常数',r'constant|term'),
        A('14+14+14','系数求和',r'coefficient|a\s*\+\s*b\s*\+\s*c|sum',['s1','s2'])])
    add(35,'两个正整数x,y满足x²+y²90、xy27。',[
        A('90+2*27','(x+y)²恒等式',r'square|x\s*\+\s*y|sum'),
        A('sqrt(144)','因正数和取正根',r'positive|square root|sqrt|root',['s1'])])
    add(28,'一个变形虫第一天末即分裂，以后每日翻倍，共7天。',[
        A('2^7','每日倍增7次',r'amoeba|seven|day|doubl')])
    add(1054,'六位不同讲者，Jones必须先于Smith。',[
        A('6!','不同讲者全排列',r'order|arrang|permut|lecture|total'),
        A('6!/2','交换两人顺序对称恰一半',r'half|symmetr|before|after')])
    add(117,'H10，MATH35，TEAM42，MEET38，单字母值可为任意整数。',[
        A('35-10','MATH去H得到MAT',r'MAT|H|35'),A('42-25','TEAM去MAT得到E',r'TEAM|E|25',['s1']),
        A('38-2*17','MEET去两个E得到M+T',r'MEET|M|T|17',['s2']),A('25-4','MAT去M+T得A',r'MAT|A|sum',['s1','s3'])])
    add(82,'两数和22差4，求较大者。',[
        F('2*x','26','两式相加消去较小者',r'add|sum|equation'),Q('x','13','解较大数',solve,['s1']),
        A('(22+4)/2','和差公式直接求较大数',r'larger|greater|sum|difference')])
    add(1308,'所有实数满足可加性，f4=5；只使用整数加性，不假设连续。',[
        A('5/4','四个f1之和为f4',r'f\s*\(\s*4\s*\)|4\s*f\s*\(\s*1\s*\)|additiv'),
        A('5*5/4','整数可加性求f5',r'f\s*\(\s*5\s*\)|five|5',['s1'],variants=['5+5/4','5*(5/4)'])])
    add(134,'首一二次f，f0=4，f1=10。',[
        Q('c','4','代入x0识别常数',r'f\s*\(\s*0\s*\)|constant'),
        F('1+b+4','10','代入x1',r'f\s*\(\s*1\s*\)|substitut'),Q('b','5','解一次系数',solve,['s2'])])
    add(1270,'b²f(a)=a²f(b)，f2非零；求(f5−f1)/f2。',[
        A('25/4','分别取(a,b)=(5,2)',r'f\s*\(\s*5\s*\)|a\s*=\s*5|25'),
        A('1/4','分别取(a,b)=(1,2)',r'f\s*\(\s*1\s*\)|a\s*=\s*1'),
        A('25/4-1/4','相减同分母的比例',r'f|ratio|subtract',['s1','s2'])])
    add(437,'f(x)=6x−9，g(x)=x/3+2，求f(g(x))−g(f(x))。',[
        F('6*(x/3+2)-9','2*x+3','按定义代入复合函数',r'f|compos|substitut'),
        F('(6*x-9)/3+2','2*x-1','按定义代入另一复合函数',r'g|compos|substitut'),
        A('3-(-1)','两复合函数相减常数项',r'differ|subtract|f|g',['s1','s2'])])
    add(0,'分段ax+3(x>2),x−5(−2≤x≤2),2x−b(x<−2)，连续。',[
        F('2*a+3','-3','在2左右极限相等',r'continu|limit|2'),Q('a','-3','解右端连续系数',solve,['s1']),
        F('-4-b','-7','在−2左右极限相等',r'continu|limit|-2'),Q('b','3','解左端连续系数',solve,['s3']),
        A('-3+3','求a+b',r'a\s*\+\s*b|sum',['s2','s4'])])
    add(1008,'分段ax+3(x>0),ab(x0),bx+c(x<0)，f2=5,f0=5,f−2=−10。',[
        F('2*a+3','5','正分支代入2',r'f|posit|2'),Q('a','1','解a',solve,['s1']),
        Q('b','5','利用ab5及a1',r'f|substitut|a\s*=\s*1',['s2']),
        F('-2*b+c','-10','负分支代入−2',r'f|negative|-2'),Q('c','0','代入b5求c',solve,['s3','s4'])])
    add(1052,'Diana比Eduardo小3，Eduardo比Chad大4，Faye比Chad大3，Diana14。',[
        A('14+3','由Diana年龄求Eduardo',r'Eduardo|older|age'),
        A('17-4','由Eduardo求Chad',r'Chad|age',['s1']),A('13+3','由Chad求Faye',r'Faye|age',['s2'])])
    add(99,'睡眠和咖啡量反比，9小时对应2加仑，求6小时所需。',[
        A('9*2','反比例常数',r'invers|constant|product|k'),A('18/6','已知常数除新睡眠时间',r'coffee|gallon|6',['s1'])])
    add(482,'x,y正且4x+9y60，求xy最大；AM-GM并须可取等。',[
        A('(60/2)^2/36','AM-GM给乘积上界',r'AM.GM|arithmetic.geometric|maximum|equal'),
        F('4*x','9*y','达到AM-GM等号条件',r'equal|attain'),Q('x','15/2','联立取等条件与和',solve,['s2']),
        Q('y','10/3','联立取等条件与和',solve,['s2'])])
    for i,var,base,delta,length,root in [(129,'y',5,8,10,11),(1042,'x',3,3,5,7)]:
        add(i,f'两点坐标差的已知水平部分{delta}，垂直分量{var}−{base}，距离{length}，{var}>0。',[
            F(f'{delta}^2+({var}-{base})^2',str(length**2),'距离公式平方',r'distance|Pythag|squar'),
            Q(var,str(root),'解方程并按正数域选择',r'positive|>\s*0|given|since|根',['s1'])])
    add(1039,'x,y反比；先有x+y42、x2y，后x−8。',[
        F('3*y','42','代入x2y',r'substitut|twice|sum|3y'),Q('y','14','求初始y',solve,['s1']),
        A('28*14','两数乘积是反比例常数',r'constant|invers|product'),A('392/(-8)','用新x除反比例常数',r'-8|invers',['s3'])])
    for i,disc,total,a,c in [(1021,64,10,2,8),(39,400,29,4,25)]:
        add(i,f'ax²+{int(disc**.5)}x+c恰一实根，a+c{total}且a<c。',[
            A(f'{disc}/4','判别式为0求ac',r'discriminant|one.{0,12}(?:root|solution)|double'),
            Q('a',str(a),'和积及a<c选择小系数',solve,['s1']),Q('c',str(c),'和积及a<c选择大系数',solve,['s1'])])
    add(15,'15人4天，劳动效率不变，改25人。',[
        A('15*4','总人日固定',r'work|constant|invers|man|men'),A('60/25','总工作除人数',r'day|25',['s1'])])
    add(1051,'Jim+Bob180，Bob−Jim等于Bob一半。',[
        F('3*b','360','两式相加消元',r'add|equation|solv'),Q('b','120','求Bob体重',solve,['s1']),
        A('180/(1+1/2)','用Jim等于Bob一半直接求Bob',r'Bob|weight|half')])
    add(1016,'x+y399，x/y.9，求y−x。',[
        F('1.9*y','399','代入x.9y',r'substitut|sum|equation'),Q('y','210','求y',solve,['s1']),
        Q('x','189','回代求x',solve,['s2']),A('210-189','求差',r'differ|y\s*-\s*x',['s2','s3'])])
    add(128,'水为容量1/5，加3升变1/4。',[
        A('1/4-1/5','新增水对应容量分数',r'fraction|add|tank|capacity'),
        A('3/(1/4-1/5)','新增升数除容量分数',r'capacity|liter|tank',['s1'])])
    add(1307,'a1=19，a9=99，n≥3时an为前n−1项平均。',[
        F('19+x','198','先证明a3以后的项相等再用a3=99',r'equal|same|constant|a.{0,5}3'),
        Q('x|a','179','由a1+a2=198求a2',solve,['s1'])],
        '递推常值证明尚无通用自然语言识别；仅当模型明确写出同值依据时覆盖该路线。')
    add(94,'A+B4小时、A+C5小时、B+C6小时，求三管共同时间。',[
        A('1/4+1/5+1/6','相加得到两倍总速度',r'rate|hose|fill|speed'),
        A('(1/4+1/5+1/6)/2','除2得到总速度',r'rate|half|2',['s1']),
        A('120/37','总速度倒数',r'time|hour|reciprocal',['s2'])])
    add(79,'每磅分别20及30分钟，求共同吃3磅耗时。',[
        A('1/20+1/30','共同速度相加',r'rate|pound|minute|eat'),A('3/(1/12)','总量除速度',r'time|minute|3',['s1'],variants=['3*12'])])
    add(114,'y²+10y+33配方，求平方以外常数。',[
        A('33-25','补5²后常数差',r'square|binomial|complet|5')])
    add(100,'初始15人其中5领导，每年领导换成5人，普通成员每人新增2人，共5年。',[
        A('15-5','初始普通成员',r'regular|member|leader'),A('10*3^5','普通成员每年变3倍',r'regular|tripl|year',['s1']),
        A('2430+5','加入恒定5名领导',r'leader|total',['s2'])])
    add(1288,'p模x+1余5，模x+5余−7，求模乘积的低次余式。',[
        F('-a+b','5','余式ax+b代入−1',r'remainder|linear|substitut|theorem'),
        F('-5*a+b','-7','余式代入−5',r'remainder|substitut|theorem'),Q('a','3','解一次系数',solve,['s1','s2']),
        Q('b','8','解常数系数',solve,['s1','s2'])])
    add(252,'公平骰子为1则重掷，其余停止，平年365天。',[
        A('1/(5/6)','几何分布停止概率5/6，期望其倒数',r'geometric|expect|stop'),
        A('365*6/5','每日掷数期望的线性相加',r'year|365|expect',['s1'],variants=['365*(6/5)'])])
    add(60,'ax+(a+1)y=a+2过(4,−8)。',[
        F('4*a-8*(a+1)','a+2','将点代入直线',r'substitut|point|4'),Q('a','-2','解参数',solve,['s1'])])
    add(170,'独立4场，每场胜率3/4，全部赢。',[
        A('(3/4)^4','独立事件概率相乘',r'independen|four|4|probab')])
    add(102,'y2x+13与6y+ax6垂直。',[
        F('2*(-a/6)','-1','垂直非竖直线斜率积−1',r'perpendicular|slope'),Q('a','3','解参数',solve,['s1'])])
    add(1020,'|x−3|=2x+4，分x≥3及x<3讨论，后者可行。',[
        F('3-x','2*x+4','x<3时绝对值取3−x',r'x\s*<\s*3|less than 3|negative|case'),
        Q('x','-1/3','解方程并回查分支',solve,['s1'])])
    add(158,'6科选4，必有English且至少一门数学（Algebra/Geometry）。',[
        A('choose(5,3)','先固定English后选五科中的三科',r'English|choos|combin'),
        A('10-1','减去仅History/Art/Latin组合',r'exclude|subtract|without|no math',['s1'])])
    add(686,'向量模6/8，和的模11，求夹角余弦。',[
        A('(11^2-6^2-8^2)/2','和向量模平方恒等式求点积',r'dot|scalar|cos|square'),
        A('(21/2)/(6*8)','点积除模乘积',r'cos|angle',['s1'])])
    add(244,'3校各5人，主办校选2，另两校各选1，主办学校3种。',[
        A('choose(5,2)','主办校选2人组合',r'host|choos|school'),
        A('3*10*5*5','主办与代表选择相乘',r'host|school|total',['s1'])])
    add(206,'1至12全排列，前6项降序后7项升序，谷底共享a6。',[
        A('choose(11,5)','谷底固定1，其余11个选5个在左侧',r'minimum|smallest|1|left|choos')])
    # 几何标注保留具体角实体和图中拓扑。基准常数不是任意数值匹配。
    def angle_cp(names,expr,rule,basis,parents=()):
        aliases='|'.join('angle'+n for n in names.split('|'))
        return Q('(?:'+aliases+')',expr,rule,basis,parents)
    G=angle_cp
    add(899,'A,C,B,D沿圆顺序，AB直径，角CDB35；求CBA。',[
        G('ACB|BCA','90','直径圆周角',r'diameter|Thales'),
        G('CAB|BAC|A','35','同弦CB同侧圆周角',r'same.{0,30}(?:arc|chord)|inscribed|circumfer'),
        G('CBA|ABC|B','180-90-35','同一三角形内角和',r'triangle|sum|90|180',['s1','s2'])])
    add(852,'AB直径，C,D为图中圆上点，ADC54；求CAB。',[
        G('ABC|CBA|B','54','同弧AC的圆周角',r'same.{0,30}(?:arc|chord)|inscribed|circumfer'),
        G('ACB|BCA','90','直径圆周角',r'diameter|Thales'),G('CAB|BAC|A','180-90-54','三角形内角和',r'triangle|180|90',['s1','s2'])])
    for i,a,target in [(986,26,'OBC|CBO'),(894,50,'OBC|CBO')]:
        add(i,f'ABC同圆O，A在大弧BC上，BAC{a}，OB=OC，求OBC。',[
            G('BOC|COB',f'2*{a}','同小弧圆心角是圆周角2倍',r'central|inscribed|circumfer|twice|double'),
            G(target,f'(180-2*{a})/2','半径等长的等腰三角形底角',r'isosceles|OB\s*=\s*OC|radii|radius',['s1'])])
    add(904,'AB直径，ABC65，OA=OC，求OCA。',[
        G('AOC|COA','2*65','同小弧AC圆心角圆周角关系',r'central|inscribed|twice|double'),
        G('OCA|ACO','(180-130)/2','半径等长等腰底角',r'isosceles|OA\s*=\s*OC|radii',['s1'])])
    add(953,'AB直径，ACO50，OAOC等长，B在大弧AC上。',[
        G('OAC|CAO','50','半径等长底角相等',r'isosceles|OA\s*=\s*OC|radii'),
        G('AOC|COA','180-2*50','三角形角和',r'triangle|180',['s1']),
        G('ABC|CBA|B','80/2','同弧圆周角为圆心角一半',r'inscribed|central|half',['s2'])])
    add(940,'AB直径，A,C,B,D同圆，ADB20，求BAC。',[
        G('ABC|CBA|B','20','同弦AC同弧圆周角',r'same.{0,30}(?:arc|chord)|inscribed|circumfer'),
        G('ACB|BCA','90','直径圆周角',r'diameter|Thales'),G('BAC|CAB|A','180-90-20','三角形角和',r'triangle|180|90',['s1','s2'])],
        '注意给定D在原图实际为ADC角（原先简记ADB不严谨）；同弦AC，须以图为准。')
    D['940']['trusted_premises'][0]['text']='AB直径，A,C,B,D同圆，ADC20，求BAC；C,D在弦AB两侧。'
    add(720,'AB直径，ABC70，C,D位于弦AC同侧开弧，求BDC。',[
        G('ACB|BCA','90','直径圆周角',r'diameter|Thales'),G('BAC|CAB|A','180-90-70','三角形角和',r'triangle|180|90',['s1']),
        G('BDC|CDB|D','20','同弦AC的同侧圆周角',r'same.{0,30}(?:arc|chord)|inscribed|circumfer',['s2'])])
    add(839,'BC直径，ABC35，A,D同圆且截取同弧AC。',[
        G('BAC|CAB|A','90','直径圆周角',r'diameter|Thales'),G('ACB|BCA|C','180-90-35','三角形角和',r'triangle|180|90',['s1']),
        G('ADB|BDA|D','55','同弧AB圆周角',r'same.{0,30}(?:arc|chord)|inscribed|circumfer',['s2'])])
    add(1000,'ABAC等长，ABC70，O外心，求BOC的小圆心角。',[
        G('ACB|BCA|C','70','等腰三角形底角相等',r'isosceles|AB\s*=\s*AC|equal'),
        G('BAC|CAB|A','180-70-70','三角形角和',r'triangle|180',['s1']),
        G('BOC|COB','2*40','小弧BC圆心角为对应圆周角2倍',r'central|inscribed|twice|double',['s2'])])
    add(988,'ABC同圆，AC3，B30度，求外接圆半径。',[
        A('3/(2*(1/2))','扩展正弦定理，sin30=1/2',r'sine|sin|circumradius|radius',variants=['3/(2*.5)'])])
    add(889,'同时旗杆影20，小华影2，身高1.6，平行阳光相似。',[
        A('1.6*20/2','同一时刻相似三角形高影比例',r'similar|ratio|shadow|proportion')])
    add(344,'圆台上下底面积25π225π，高24；求切去小锥高度。',[
        A('sqrt(25/225)','相似锥半径比为面积比平方根',r'area|radius|ratio|similar'),
        F('3*x','x+24','相似高比1:3',r'similar|ratio|height'),Q('x|h','12','解小锥高度',solve,['s2'])])
    add(845,'AB10为直径，BC6，OD垂直AC且O为AB中点。',[
        A('6/2','弦垂径给D中点，三角形中位线OD等于BC/2',r'midpoint|mid.segment|midline|parallel|perpendicular')])
    # 32道原始Validation：题目先固定，规则会用于开发，因此如实标记development validation。
    add(44,'sqrt(x+24)/sqrt(x−24)=7，实数主根，x>24。',[
        F('(x+24)/(x-24)','49','定义域允许平方并保留x>24',r'squar|both sides'),
        Q('x','25','解并回查定义域',solve,['s1'])])
    add(42,'(4b+19)/(6b+11)=.76，b正整数。',[
        F('100*b+475','114*b+209','19/25交叉相乘',r'cross|multipl|fraction|19'),
        Q('b','19','解线性方程',solve,['s1'])])
    add(1354,'正数a,b几何均值sqrt3，谐均值3/2。',[
        F('a*b','3','几何均值平方为乘积',r'geometric|product'),
        F('a+b','4','谐均值2ab/(a+b)',r'harmonic',['s1']),
        A('1*3','回查候选根乘积',r'root|number|solv|check',['s2'])])
    add(1038,'a+b260，b+c245，c+d270，求a+d。',[
        A('260-245','两等式相减求a−c',r'subtract|Abby|Cindy|a\s*-\s*c'),
        A('15+270','a−c加c+d',r'add|Damon|a\s*\+\s*d',['s1'])])
    add(87,'分式(5x+2)/((x−10)(x+3))=A/(x−10)+B/(x+3)，A/B常数。',[
        F('5*x+2','a*(x+3)+b*(x-10)','先清分母变成多项式恒等式',r'multipl|denominator|clear'),
        F('13*a','52','多项式恒等式在x10取值',r'x\s*=\s*10|setting.{0,8}10|substitut',['s1']),
        Q('a|A','4','解A',solve,['s2']),Q('b|B','1','清分母后代x−3求B',r'-3|coefficient|solv',['s1'])])
    add(16,'4x+7y+c0，两轴截距和22。',[
        F('-c/4-c/7','22','令另一坐标为0得到两截距并求和',r'intercept|sum'),Q('c','-56','解常数',solve,['s1'])])
    add(1061,'4面包6肉5奶酪，排除ham-cheddar及white-chicken，两排除事件不交。',[
        A('4*6*5','乘法原理总数',r'total|sandwich|choice'),A('120-4-5','扣除不相交禁配组合',r'discard|subtract|exclud|without',['s1'])])
    add(1022,'James比Louise大6；8年后James为Louise4年前的4倍。',[
        F('x+14','4*(x-4)','用Louise年龄x代入',r'age|substitut|Louise'),
        Q('x|l|L','10','解Louise年龄',solve,['s1']),A('10+16','两人当前年龄和',r'sum|age|total',['s2'])])
    add(74,'五个连续偶数和320，求最小；允许中间项或首项两种路径。',[
        A('320/5','等差奇数项中项等于平均',r'middle|average|mean'),
        A('64-4','中项减两倍公差',r'first|smallest|two|back',['s1']),
        F('5*x+20','320','直接首项建模',r'consecutive|sum|let'),Q('x|a','60','解首项',solve,['s3'])])
    add(1261,'无限等比级数和15，项平方级数和45，|r|<1。',[
        F('5*(1-r)','1+r','两级数公式相除消去首项',r'sum|series|divid|substitut|simplif'),
        Q('r','2/3','解公比并回查收敛',solve,['s1']),A('15*(1-2/3)','代入首项=和*(1−r)',r'first|a|substitut',['s2'])])
    add(70,'a+b=c+d，a+d=b+c+4，c5；求a。',[
        F('a-c','2','两式相加消元',r'add|equation|simplif'),Q('a','7','代入c5',solve,['s1'])])
    add(596,'a/(a+27)=.865=173/200，a正整数。',[
        F('27*a','4671','交叉相乘化简',r'cross|multipl|fraction|simplif'),Q('a','173','解线性方程',solve,['s1'])])
    add(512,'N除11余2，N<100，求最大N。',[
        A('(100-2)/11','余数条件转商的严格上界',r'coin|11|integer'),
        A('11*8+2','商取最大整数8回代',r'integer|8|largest|max')])
    add(524,'正整数n的正因数积729=3^6，仅含素因子3。n=3^t。',[
        F('t*(t+1)/2','6','素数幂因数乘积指数为0+…+t',r'divisor|exponent|power|prime'),
        Q('t','3','解非负整数指数',solve,['s1']),A('3^3','还原n',r'n|power|3',['s2'])])
    add(173,'1..150均匀抽数，平方12个、立方5个、交集六次幂2个。',[
        A('12+5-2','平方和立方集合容斥',r'square|cube|inclusion|overlap'),
        A('150-15','求既非平方也非立方的补集',r'neither|subtract|remain',['s1']),
        A('135/150','均匀概率除样本空间',r'probab|fraction',['s2'])])
    add(989,'ABC同圆O，OCA38；OAOC半径等长，B在大弧AC上。',[
        G('OAC|CAO','38','等腰底角相等',r'isosceles|OA\s*=\s*OC|radii'),
        G('AOC|COA','180-2*38','三角形内角和',r'triangle|180',['s1']),
        G('ABC|CBA|B','104/2','同小弧AC圆周角为圆心角一半',r'inscribed|central|half',['s2'])])
    add(934,'AB直径，C,D在图中弦AC同侧，CAB24。',[
        G('ACB|BCA','90','直径圆周角',r'diameter|Thales'),G('ABC|CBA|B','180-90-24','三角形内角和',r'triangle|90|180',['s1']),
        G('ADC|CDA|D','66','同弦AC同侧圆周角',r'same.{0,30}(?:arc|chord)|inscribed|circumfer',['s2'])])
    add(724,'ABAC等长，A36，BD平分ABC且D位于AC上，求BDC。',[
        G('ABC|CBA|B|ACB|BCA|C','(180-36)/2','等腰三角形底角',r'isosceles|AB\s*=\s*AC|equal'),
        G('DBC|CBD','72/2','BD为角平分线',r'bisect',['s1']),G('BDC|CDB|1','180-72-36','BDC三角形角和',r'triangle|180|sum',['s1','s2'])])
    add(779,'BC垂直AE于C，CD平行AB，ABC50，求ECD即角1。',[
        G('ECD|DCE|1','90-50','垂直及平行对应角的余角',r'parallel|perpendicular|complement')])
    add(742,'CD直径，A,B在同一侧开弧CD，ABD20，求ADC。',[
        G('CAD|DAC','90','直径圆周角',r'diameter|Thales'),
        G('ACD|DCA|C','20','同弦AD同侧圆周角',r'same.{0,30}(?:arc|chord)|inscribed|circumfer'),
        G('ADC|CDA|D','180-90-20','三角形角和',r'triangle|180|90',['s1','s2'])])
    add(1160,'球面孔口直径24，球缺深8，半径r>8，切面半径12。',[
        F('r^2','(r-8)^2+12^2','球截面直角三角形勾股',r'Pythag|right triangle|radius|cross.section'),
        Q('r','13','解球半径',solve,['s1'])])
    add(775,'a平行b，角1=56，角2=37，求角3（左侧三角形右下内角的对应角）。',[
        A('180-56-37','三角形内角和加平行对应角',r'triangle|parallel|correspond|sum')])
    add(920,'AB直径，BCD35，A,D,B,C同圆；求ABD。',[
        G('ADB|BDA','90','直径圆周角',r'diameter|Thales'),G('DAB|BAD|A','35','同弦BD同侧圆周角',r'same.{0,30}(?:arc|chord)|inscribed|circumfer'),
        G('ABD|DBA|B','180-90-35','三角形角和',r'triangle|180|90',['s1','s2'])])
    add(869,'圆锥伞母线2.5m、高1.5m，只计侧面积，不计底。',[
        A('sqrt(2.5^2-1.5^2)','勾股求底半径，单位米',r'Pythag|radius|right'),
        A('pi*2*2.5','圆锥侧面积πrl',r'lateral|surface|area',['s1'])],
        '原rationale把半径单位写cm是笔误，标注改为m；当前不支持完整自然语言单位推理，显式cm不判通过。')
    add(764,'AB切圆O于B，A/O/C共线且O在AC间，A30；D在大弧BC。',[
        G('ABO|OBA','90','切线与切点半径垂直',r'tangent|perpendicular'),
        G('AOB|BOA|COB|BOC','90-30','直角三角形及射线OA/OC同向',r'triangle|90|180',['s1']),
        G('BDC|CDB|D','60/2','同小弧BC圆周角一半',r'inscribed|central|half',['s2'])],
        '图中A,C,O共线，O→A与O→C同向；可信前提文字不能误记为O在AC之间。')
    D['764']['trusted_premises'][0]['text']='AB切圆O于B，A,C,O依次共线，射线OA/OC同向，A30；D在大弧BC。'
    add(804,'BF,CF分别平分ABC/ACB，F在三角形内，BFC115。',[
        A('180-115','三角形BFC另外两角和',r'triangle|angle|sum'),
        A('2*65','两角平分线把底角和减半',r'bisect|double|twice',['s1']),
        A('180-130','原三角形求A',r'triangle|A|sum',['s2'])])
    add(607,'a模70余64，b模105余99，求(a+b)模35。',[
        A('64+99','70及105都被35整除，只加余数',r'remainder|mod|divis'),
        A('163-4*35','在0..34内约减',r'remainder|35|mod',['s1'])])
    add(1068,'数字2,2,2,3,7,9排列六位数且首位为奇数。',[
        A('5!/3!','固定首位后五位含3个相同2',r'repeat|identical|arrang|2'),
        A('3*5!/3!','3种奇首位乘剩余排列',r'odd|three|3|first',['s1'])])
    add(1003,'矩形长=宽+15，面积至少100，正宽且最小周长。',[
        F('w^2+15*w-100','(w-5)*(w+20)','面积边界多项式因式分解',r'factor|quadratic'),
        Q('w','5','正宽最小边界',r'positive|smallest|minimum|width',['s1'])])
    add(106,'四点(0,1),(3,4),(4,3),(3,0)，周长a√2+b√10，求a+b。',[
        A('sqrt(3^2+3^2)','第一条边距离',r'distance|length|side'),
        A('sqrt(1^2+1^2)','第二边距离',r'distance|length|side'),
        A('4+2','合并周长根式后系数和',r'coefficient|a\s*\+\s*b|perimeter',['s1','s2'])])
    add(895,'PAB与PCD相似，AB2、CD6、P到CD距离2.7，求两平行线距离。',[
        A('2.7*2/6','相似对应高比等于底边比',r'similar|ratio|parallel'),
        A('2.7-.9','总高减小三角形高',r'distance|subtract|between',['s1'])])
    # 从完整自然语言断言中区分“数量”与“最大平方数”，不能只验12²=144。
    D['173']['checkpoints']=[dict(id='count'+str(k),kind='text_quantity',entity=kind,
        text_regex=rf'(?:there are|are|have)\s+(?:[0-9^()]+\s*=\s*)?(?P<value>[0-9]+)\s+perfect\s+{kind}',
        expected_expression=str(count),rule=f'区间1..150中{k}次幂数的精确计数',
        premise_ids=['given'],parents=[],basis_regex=r'150|square|cube|sixth',weight=1.)
        for k,kind,count in [(2,'squares',12),(3,'cubes',5),(6,'sixth powers',2)]]+D['173']['checkpoints']
    D['185']['checkpoints'].insert(0,dict(id='binomial_model',kind='text_quantity',entity='P(exactly one head)',
        text_regex=r'(?:probability of getting heads exactly once is|probability of (?:exactly )?one head is)\s+(?P<value>[0-9p()+*/^\s-]+)',
        expected_expression='5*p*(1-p)^4',rule='明确p为单次正面概率时，恰1次正面的二项式建模',
        premise_ids=['given'],parents=[],basis_regex=r'\bp\b.{0,50}probability.{0,40}heads',weight=1.))
    # 正常求根可能先列出所有根；只有明确选择语境才评价根选择。
    for i in ['129','1042','132','17']:
        D[i]['checkpoints'][-1]['basis_scope']='sentence'
    given_angles={'899':{'angleCDB':35},'852':{'angleADC':54},'986':{'angleBAC':26,'angleA':26},
        '904':{'angleABC':65},'953':{'angleACO':50},'940':{'angleADC':20,'angleD':20},
        '720':{'angleABC':70},'839':{'angleABC':35},'1000':{'angleABC':70},
        '989':{'angleOCA':38},'934':{'angleCAB':24},'894':{'angleBAC':50,'angleA':50},
        '724':{'angleBAC':36,'angleA':36},'742':{'angleABD':20},'920':{'angleBCD':35},
        '764':{'angleBAO':30,'angleA':30}}
    for i,values in given_angles.items():
        D[i]['given_bindings']=values
        for name,value in list(values.items()):values['angle'+name[5:][::-1]]=value
    # 合法替代路径共用同一检查点ID与权重，不能因写两种证明重复拿分。
    def alt(i,index,point):D[str(i)]['checkpoints'][index].setdefault('alternatives',[]).append(point)
    D['1013']['checkpoints'][0]=dict(D['1013']['checkpoints'][0],
        expressions=['10^(.5+.3+.2+.1+.9)'],expected_expression='100')
    D['35']['checkpoints'][0]['basis_regex']+=r'|identity|a\s*\+\s*b'
    alt(35,1,Q(r'a\+b|x\+y','12','取正平方根',r'positive|square root|root',['s1']))
    alt(1040,0,A('(60/100*100+80/100*900)/(100+900)','加权平均（不逐组复述也合法）',r'weighted|overall|percentage'))
    alt(7,0,F('12*d+13+14*d^2+2*d+1','14*d^2+14*d+14','多项式合并同类项',r'combin|term|coefficient'))
    alt(7,1,Q('b','14','合并常数项',r'constant|term|coefficient'))
    alt(7,2,Q(r'a\+b\+c','42','系数求和',r'coefficient|a\s*=\s*14',['s1','s2']))
    for i,disc in [('1021',64),('39',400)]:
        alt(i,0,F('a*c',str(disc//4),'由判别式为0解ac',r'discriminant'))
    alt(1051,0,F('b/2+b','180','代入Jim等于Bob一半',r'substitut|weight'))
    alt(128,0,F('x/5+3','x/4','加3升使容量分数改变',r'liter|tank|full'))
    alt(128,1,Q('x|c','60','解容量方程',solve,['s1']))
    alt(100,0,Q('r','10','由总人数减5名领导',r'r\s*\+\s*5\s*=\s*15'))
    alt(100,1,A('810+810*2','逐年递推第5次倍增3倍',r'fifth|year|regular'))
    for p in D['1288']['checkpoints'][:2]:p['basis_regex']+=r'|p\s*\(\s*-'
    alt(252,0,F('e','1+e/6','一次掷骰加掷1后的剩余期望',r'expected|roll|expectation'))
    alt(244,1,A('3*choose(5,2)*5*5','独立学校选择乘法',r'host|school|representative'))
    # 此路线的组合数本身未独立写成等式，因此不额外强制s1的解析成功。
    alt(889,0,F('1.6/2','x/20','相似高影比例建模',r'shadow|flagpole|height'))
    alt(845,0,A('sqrt(5^2-4^2)','半径5、半弦4组成直角三角形',r'perpendicular|OA|AD'))
    alt(988,0,Q('r|R','3','30-60-90三角形、半径为直径一半',r'diameter|radius'))
    alt(904,0,G('ACB|BCA','90','直径圆周角路线',r'diameter'))
    alt(904,1,G('OCA|ACO','25','直角三角形余角再用OAOC等腰',r'OA\s*=\s*OC',['s1']))
    alt(953,1,G('ACB|BCA','90','替代直径圆周角路线',r'diameter'))
    alt(953,2,G('ABC|CBA|B','40','直角三角形余角',r'90|triangle',['s1','s2']))
    # 验证集模板同样预先冻结；该Val已参与规则开发，不能称盲测。
    alt(42,0,F('25*(4*b+19)','19*(6*b+11)','等价交叉相乘形式',r'cross|multipl|19'))
    alt(44,0,F('x+24','49*(x-24)','平方后等价交叉相乘形式',r'squar'))
    alt(1038,0,F('a-c','15','用(a+b)减(b+c)消元',r'subtract'))
    alt(1038,1,Q(r'a\+d','285','再加c+d',r'add|sum',['s1']))
    alt(1061,1,A('120-4-5','不相交禁配数相减',r'order|combination|exclude|subtract'))
    alt(70,0,F('a','c+2','两式相加消元另一等价形式',r'add|equation|simplif'))
    D['70']['given_bindings']={'c':5}
    alt(596,0,F('135*a','865*27','以千分数交叉相乘',r'fraction|multipl|rewrite'))
    alt(74,0,F('5*n','320','用中间项n代表5项',r'middle|sum|five'))
    alt(74,1,A('64-4','由中项退两项',r'smallest|first',['s1']))
    alt(895,0,F('(2.7-x)/2.7','1/3','相似两三角形高比',r'similar|ratio|parallel'))
    alt(895,1,Q('x','1.8','解两平行线间距',solve,['s1']))
    D['869']['checkpoints'][0]['expected_unit']='m'
    D['44']['checkpoints'][0]['basis_regex']+=r'|sqrt'
    alt(42,0,F('4*b+19','.76*(6*b+11)','等式两边乘正分母',r'multipl'))
    D['1354']['checkpoints'][0]['basis_regex']+=r'|squar'
    D['1354']['checkpoints'][1]['basis_regex']+=r'|Cross.multipl'
    alt(1354,2,F('(b-1)*(b-3)','0','和积方程因式分解',r'factor',['s1','s2']))
    alt(596,0,F('.135*a','23.355','用十进制等价交叉相乘',r'multipl|subtract'))
    # 圆周角关系若仅写同一角的简写，必须在本题显式记录等价实体。
    for i in ['986','894']:
        D[i]['checkpoints'][1].setdefault('alternatives',[]).append(
            G('C','(180-'+str(52 if i=='986' else 100)+')/2','OBC等腰三角形的C底角',r'OB\s*=\s*OC',['s1']))
    D['742']['checkpoints'][1]['basis_regex']+=r'|ABD'
    for p in D['106']['checkpoints'][:2]:
        p['expressions']+=['sqrt((3-0)^2+(4-1)^2)' if p['id']=='s1' else 'sqrt((4-3)^2+(3-4)^2)']
    alt(106,2,Q(r'a\+b','6','周长两根式的系数和',r'perimeter|a\s*=\s*4',['s1','s2']))
    alt(804,1,F('angleABC+angleACB','2*(angleFBC+angleFCB)','角平分线使角和加倍',r'bisect',['s1']))
    # 上一检查点已给两个小角和65，只有明确写出角和才绑定其数值。
    # 暂不把这个符号角和自动解算，保留unknown以免补写模型证明。
    return D


def main():
    """冻结题目、审阅图、可信标注与旧SFT原文；生成逐题可复核HTML。"""
    raw=[json.loads(l) for l in (HERE/'selected_raw.jsonl').read_text().splitlines()]
    definitions=annotations()
    assert len(raw)==96 and len(definitions)==96
    train_source=ROOT/'results/visualmath/sft/m3cot/llamafactory_v2_b_r16_out4096_b16_train_diagnostic/scored_predictions.jsonl'
    val_source=ROOT/'results/visualmath/grpo/eval/m3cot_noann_sft_b_val112_20261104/scored_predictions.jsonl'
    real={}
    for path in [train_source,val_source]:
        for line in path.read_text().splitlines():
            r=json.loads(line);real[r['sample_id']]=dict(text=r.get('raw_output',r.get('output')),source=str(path.relative_to(ROOT)))
    allspec=[];reviews=[];runtime={'train':[],'validation':[]};seen=set()
    original_files={}
    for index,r in enumerate(raw):
        key=r['original_id'].split('-')[-1];spec=definitions[key]
        source=ROOT/f'datasets/processed/visualmath/sft/llamafactory_cot_v2/m3cot_math_cot_v2_{r["split"]}.json'
        for source_path in [source,ROOT/r['original_file']]:
            if str(source_path) not in original_files:original_files[str(source_path)]=digest(source_path)
        assert r['image_sha256']==digest(r['images'][0]) and r['split'] in runtime
        assert r['id'] not in seen;seen.add(r['id'])
        spec.update(sample_id=r['id'],original_id=r['original_id'],split=r['split'],topic=r['topic'],
            image_path=r['images'][0],image_sha256=r['image_sha256'],source_file=r['original_file'],source_row=r['row_index'],
            context=r['context'],question=r['question'],choices=r['choices'],outer_gold=r['answer'],
            review=dict(annotator='assistant',human_reviewed=False,image_inspected=True,
                evidence_sheet=str(HERE/f'review_{index//8:02}.jpg'),
                scope='facts/rules/checkpoint manual AI review; not an independent expert certification'),
            validation_use='development; not blind' if r['split']=='validation' else 'training',
            schema='span-process-v2',unsupported_methods='unknown; never interpret extraction failure as math error')
        # 原v2 user逐字保留，后续读到的是同一个输入协议。
        user=r['messages'][0]
        assert len(r['messages'])==2 and user['role']=='user'
        runtime[r['split']].append(dict(messages=[user],images=r['images'],solution=r['answer'],sample_id=r['id'],
            source_split=r['split'],topic=r['topic'],source_file=r['original_file'],source_row=r['row_index'],
            process_spec=json.dumps(spec,ensure_ascii=False)))
        original=real[r['id']];result=assess(original['text'],spec)
        for step in result['steps']:
            for span in [step['span'],*step.get('parent_evidence',[]),step.get('basis_span')]:
                if span:assert original['text'][span['start']:span['end']]==span['text']
        reviews.append(dict(sample_id=r['id'],split=r['split'],model='SFT B',source=original['source'],
            output=original['text'],result=result,review_status='awaiting_AI_spot_and_error_review',human_reviewed=False))
        allspec.append(spec)
    for split,values in runtime.items():rows(HERE/f'{split}.jsonl',values)
    rows(HERE/'specifications.jsonl',allspec);rows(HERE/'original_output_annotations.jsonl',reviews)
    summary=dict(counts={s:len(v) for s,v in runtime.items()},human_reviewed=False,no_test_read=True,
        raw_prompt_identical=True,checkpoint_count=sum(len(s['checkpoints']) for s in allspec),
        preliminary_by_split={s:dict(n=len(v:=[r for r in reviews if r['split']==s]),
            nonzero_S=sum(r['result']['S']>0 for r in v),E=sum(r['result']['E']>0 for r in v),
            mean_S=sum(r['result']['S'] for r in v)/len(v)) for s in runtime},
        validation_is_development=True,training_ready=False)
    write(HERE/'annotation_summary.json',summary)
    cards=[]
    for spec,review in zip(allspec,reviews):
        cards.append('<article><h2>'+spec['sample_id']+' '+spec['split']+'</h2><img src="'+
            spec['image_path']+'"><h3>可信条件及检查点</h3><pre>'+html.escape(json.dumps(spec,ensure_ascii=False,indent=2))+
            '</pre><h3>模型原文</h3><pre>'+html.escape(review['output'])+'</pre><h3>原文位置与判分</h3><pre>'+
            html.escape(json.dumps(review['result'],ensure_ascii=False,indent=2))+'</pre></article>')
    (ROOT/'reports/process_reward_annotations_review.html').write_text('<meta charset="utf-8"><style>body{max-width:1200px;margin:auto}pre{white-space:pre-wrap}img{max-width:900px}article{border-bottom:4px solid #888}</style>'+''.join(cards))
    write(HERE/'source_manifest.json',dict(source_sha256=original_files,original_outputs_sha256={str(p):digest(p) for p in [train_source,val_source]},
        no_test_read=True,source_revision='48cf35001d595a6b0290c82c897a4b4563390821'))
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
