"""Small paired multilingual development panel with executable code golds.

These authored probes are regression diagnostics, not published benchmark scores
or training data. Code prompts share identical hidden tests across languages.
"""
import json
import random

LANGS=('en','hi','bn','ta','te','kn','mr','gu')
MODES=('off','low','high')
CODE={
'en':('Write a Python function `sum_even(nums)` returning the sum of the even integers in nums. Return only Python code.',
      'Write a Python function `longest_unique(s)` returning the length of the longest contiguous substring without repeated characters. Treat characters as Python str elements. Return only Python code.'),
'hi':('Python फ़ंक्शन `sum_even(nums)` लिखें, जो nums में मौजूद सम पूर्णांकों का योग लौटाए। केवल Python कोड दें।',
      'Python फ़ंक्शन `longest_unique(s)` लिखें, जो बिना दोहराए गए अक्षरों वाली सबसे लंबी लगातार उपस्ट्रिंग की लंबाई लौटाए। अक्षरों को Python str के तत्व मानें। केवल Python कोड दें।'),
'bn':('একটি Python ফাংশন `sum_even(nums)` লিখুন, যা nums-এর জোড় পূর্ণসংখ্যাগুলির যোগফল ফেরত দেয়। শুধু Python কোড দিন।',
      'একটি Python ফাংশন `longest_unique(s)` লিখুন, যা কোনো অক্ষর পুনরাবৃত্তি ছাড়া দীর্ঘতম একটানা সাবস্ট্রিংয়ের দৈর্ঘ্য ফেরত দেয়। অক্ষর বলতে Python str-এর উপাদান বোঝাবে। শুধু Python কোড দিন।'),
'ta':('nums பட்டியலில் 2-ஆல் மீதியின்றி வகுபடும் முழு எண்களின் கூட்டுத்தொகையைத் தரும் `sum_even(nums)` என்ற Python செயல்பாட்டை எழுதவும். Python குறியீட்டை மட்டும் தரவும்.',
      'எழுத்துகள் மீண்டும் வராத மிக நீண்ட தொடர்ச்சியான துணைச்சரத்தின் நீளத்தைத் தரும் `longest_unique(s)` என்ற Python செயல்பாட்டை எழுதவும். எழுத்துகளை Python str உறுப்புகளாகக் கருதவும். Python குறியீட்டை மட்டும் தரவும்.'),
'te':('numsలోని సరి పూర్ణసంఖ్యల మొత్తాన్ని ఇచ్చే Python ఫంక్షన్ `sum_even(nums)` రాయండి. Python కోడ్ మాత్రమే ఇవ్వండి.',
      'అక్షరాలు పునరావృతం కాని అతి పొడవైన వరుస ఉపస్ట్రింగ్ పొడవును ఇచ్చే Python ఫంక్షన్ `longest_unique(s)` రాయండి. అక్షరాలను Python str అంశాలుగా పరిగణించండి. Python కోడ్ మాత్రమే ఇవ్వండి.'),
'kn':('nums ಪಟ್ಟಿಯಲ್ಲಿರುವ ಸಮ ಪೂರ್ಣಾಂಕಗಳ ಮೊತ್ತವನ್ನು ನೀಡುವ Python ಕಾರ್ಯ `sum_even(nums)` ಬರೆಯಿರಿ. Python ಕೋಡ್ ಮಾತ್ರ ನೀಡಿ.',
      'ಯಾವ ಅಕ್ಷರವೂ ಪುನರಾವರ್ತನೆಯಾಗದ ಅತಿ ಉದ್ದದ ನಿರಂತರ ಉಪಸ್ಟ್ರಿಂಗ್ ಉದ್ದವನ್ನು ನೀಡುವ Python ಕಾರ್ಯ `longest_unique(s)` ಬರೆಯಿರಿ. ಅಕ್ಷರಗಳನ್ನು Python str ಅಂಶಗಳಾಗಿ ಪರಿಗಣಿಸಿ. Python ಕೋಡ್ ಮಾತ್ರ ನೀಡಿ.'),
'mr':('nums मधील सम पूर्णांकांची बेरीज परत करणारे Python फंक्शन `sum_even(nums)` लिहा. फक्त Python कोड द्या.',
      'अक्षरे पुन्हा न येणाऱ्या सर्वात लांब सलग उपस्ट्रिंगची लांबी परत करणारे Python फंक्शन `longest_unique(s)` लिहा. अक्षरे म्हणजे Python str चे घटक समजा. फक्त Python कोड द्या.'),
'gu':('nums માંના સમ પૂર્ણાંકોનો સરવાળો આપતું Python ફંક્શન `sum_even(nums)` લખો. માત્ર Python કોડ આપો.',
      'કોઈ અક્ષરનું પુનરાવર્તન ન થતું હોય તેવી સૌથી લાંબી સળંગ સબસ્ટ્રિંગની લંબાઈ આપતું Python ફંક્શન `longest_unique(s)` લખો. અક્ષરોને Python str ના ઘટકો માનો. માત્ર Python કોડ આપો.')}
JSON_ASK=dict(zip(LANGS,(
'Return only the JSON value printed by this Python code. Do not explain.',
'इस Python कोड से छपने वाला JSON मान ही दें। कोई व्याख्या न दें।',
'এই Python কোড যে JSON মানটি প্রিন্ট করে শুধু সেটিই দিন। ব্যাখ্যা করবেন না।',
'இந்த Python குறியீடு அச்சிடும் JSON மதிப்பை மட்டும் தரவும். விளக்கம் வேண்டாம்.',
'ఈ Python కోడ్ ముద్రించే JSON విలువను మాత్రమే ఇవ్వండి. వివరణ వద్దు.',
'ಈ Python ಕೋಡ್ ಮುದ್ರಿಸುವ JSON ಮೌಲ್ಯವನ್ನು ಮಾತ್ರ ನೀಡಿ. ವಿವರಣೆ ಬೇಡ.',
'हा Python कोड छापतो ते JSON मूल्यच द्या. स्पष्टीकरण देऊ नका.',
'આ Python કોડ જે JSON મૂલ્ય છાપે છે તે જ આપો. સમજાવશો નહીં.')))
MATH=dict(zip(LANGS,(
'There are 17 boxes with 24 pens each. After selling 135 pens, how many remain? Give the number.',
'17 डिब्बों में प्रत्येक में 24 पेन हैं। 135 पेन बेचने के बाद कितने पेन बचे? संख्या दें।',
'১৭টি বাক্সের প্রতিটিতে ২৪টি কলম আছে। ১৩৫টি কলম বিক্রি করার পর কতটি কলম বাকি? সংখ্যাটি দিন।',
'17 பெட்டிகளில் ஒவ்வொன்றிலும் 24 பேனாக்கள் உள்ளன. 135 பேனாக்களை விற்ற பிறகு எத்தனை மீதம்? எண்ணைத் தரவும்.',
'17 పెట్టెలలో ఒక్కో పెట్టెలో 24 పెన్నులు ఉన్నాయి. 135 పెన్నులు అమ్మిన తర్వాత ఎన్ని మిగిలాయి? సంఖ్య ఇవ్వండి.',
'17 ಪೆಟ್ಟಿಗೆಗಳಲ್ಲಿ ಪ್ರತಿಯೊಂದರಲ್ಲೂ 24 ಪೆನ್ನುಗಳಿವೆ. 135 ಪೆನ್ನುಗಳನ್ನು ಮಾರಿದ ನಂತರ ಎಷ್ಟು ಉಳಿಯುತ್ತವೆ? ಸಂಖ್ಯೆಯನ್ನು ನೀಡಿ.',
'17 खोक्यांमध्ये प्रत्येकी 24 पेन आहेत. 135 पेन विकल्यानंतर किती पेन उरले? संख्या द्या.',
'17 બોક્સમાં દરેકમાં 24 પેન છે. 135 પેન વેચ્યા પછી કેટલા બાકી છે? સંખ્યા આપો.')))
ONLY_JSON=dict(zip(LANGS,(
'Return only JSON with exactly the keys action, order_id and amount. The values are refund, ORD-204 and 350. Preserve the keys and order identifier exactly.',
'केवल JSON दें जिसमें ठीक action, order_id और amount कुंजियाँ हों। इनके मान refund, ORD-204 और 350 हैं। कुंजियाँ और ऑर्डर पहचानकर्ता जस के तस रखें।',
'শুধু JSON দিন, যেখানে ঠিক action, order_id ও amount কী থাকবে। মানগুলি হবে refund, ORD-204 ও 350। কী ও অর্ডার শনাক্তকারী হুবহু রাখুন।',
'action, order_id, amount ஆகிய விசைகள் மட்டுமே கொண்ட JSON தரவும். மதிப்புகள் refund, ORD-204, 350. விசைகளையும் ஆர்டர் அடையாளத்தையும் மாற்ற வேண்டாம்.',
'action, order_id, amount కీలు మాత్రమే ఉన్న JSON ఇవ్వండి. విలువలు refund, ORD-204, 350. కీలు, ఆర్డర్ గుర్తింపును మార్చవద్దు.',
'action, order_id, amount ಕೀಗಳು ಮಾತ್ರ ಇರುವ JSON ನೀಡಿ. ಮೌಲ್ಯಗಳು refund, ORD-204, 350. ಕೀಗಳು ಮತ್ತು ಆರ್ಡರ್ ಗುರುತನ್ನು ಬದಲಿಸಬೇಡಿ.',
'फक्त JSON द्या ज्यात नेमक्या action, order_id आणि amount कळा असतील. मूल्ये refund, ORD-204 आणि 350 आहेत. कळा व ऑर्डर ओळख जशीच्या तशी ठेवा.',
'માત્ર JSON આપો જેમાં ચોક્કસ action, order_id અને amount કી હોય. મૂલ્યો refund, ORD-204 અને 350 છે. કી અને ઓર્ડર ઓળખ બદલશો નહીં.')))


def reference_catalog():
    rng=random.Random(20261205)
    arrays=[[],[1,3,5],[0,2,-4,7],[-3,-2,-1,0,1,2,3]]+[[rng.randint(-100,100) for _ in range(rng.randrange(50))] for _ in range(80)]
    strings=['','a','aaaa','abcabcbb','😀a😀b','नमस्ते','தமிழ்','বাংলা','ಕನ್ನಡ','ગુજરાતી']
    alphabet='abcदेবাংলதமிழ்తెలುಗುಕನ್ನಡગુજરાતી😀'
    strings += [''.join(rng.choice(alphabet) for _ in range(rng.randrange(60))) for _ in range(80)]
    def brute(s):
        best=0
        for i in range(len(s)):
            seen=set()
            for ch in s[i:]:
                if ch in seen:break
                seen.add(ch);best=max(best,len(seen))
        return best
    return {'sum_even':dict(reference='def sum_even(nums):\n    return sum(x for x in nums if x % 2 == 0)\n',
                tests=[dict(args=[a],expected=sum(x for x in a if not x%2)) for a in arrays]),
        'longest_unique':dict(reference='def longest_unique(s):\n    seen = {}; start = 0; best = 0\n    for i, ch in enumerate(s):\n        start = max(start, seen.get(ch, -1) + 1)\n        seen[ch] = i\n        best = max(best, i - start + 1)\n    return best\n',
                tests=[dict(args=[s],expected=brute(s)) for s in strings])}


def tasks():
    out=[]
    code='import json\nxs = ["red", "नीला", "red", "தமிழ்"]\nprint(json.dumps(list(dict.fromkeys(xs)), ensure_ascii=False))'
    for lang in LANGS:
        for mode in MODES:
            for number,entry in enumerate(('sum_even','longest_unique')):
                out.append(dict(id=f'code/{entry}/{lang}/{mode}',task='code',family=entry,lang=lang,mode=mode,prompt=CODE[lang][number],entry_point=entry))
            out.append(dict(id=f'trace/{lang}/{mode}',task='json',family='code-trace',lang=lang,mode=mode,
                prompt=JSON_ASK[lang]+'\n```python\n'+code+'\n```',gold=['red','नीला','தமிழ்']))
            out.append(dict(id=f'contract/{lang}/{mode}',task='json',family='customer-json',lang=lang,mode=mode,
                prompt=ONLY_JSON[lang],gold=dict(action='refund',order_id='ORD-204',amount=350)))
            out.append(dict(id=f'math/{lang}/{mode}',task='number',family='pens',lang=lang,mode=mode,prompt=MATH[lang],gold=273))
    return out


# Executed only inside the verifier container; never on the training/eval host.
VERIFIER=r'''import contextlib,io,json,multiprocessing,resource,signal,sys
from evalplus.sanitize import sanitize

def child(row,spec,pipe):
    try:
        resource.setrlimit(resource.RLIMIT_CPU,(3,3));resource.setrlimit(resource.RLIMIT_AS,(768<<20,768<<20))
        signal.alarm(5)
        with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            code=sanitize(row['code'],entrypoint=row['entry_point']);namespace={}
            exec(compile(code,'candidate.py','exec'),namespace)
            fn=namespace[row['entry_point']]
            for case in spec['tests']:
                if fn(*case['args'])!=case['expected']:pipe.send(False);return
        pipe.send(True)
    except BaseException:
        try:pipe.send(False)
        except BaseException:pass

catalog=json.load(open('/work/catalog.json'))
for line in open('/work/samples.jsonl'):
    row=json.loads(line);parent,other=multiprocessing.Pipe(False)
    process=multiprocessing.Process(target=child,args=(row,catalog[row['entry_point']],other));process.start();other.close()
    try:passed=bool(parent.poll(8) and parent.recv())
    except (EOFError,OSError):passed=False
    process.join(1)
    if process.is_alive():process.kill();process.join()
    parent.close();print(json.dumps(dict(id=row['id'],passed=passed)),flush=True)
'''
