//! Small frequency lists the scorer holds readings to: the commonest Chinese, Japanese
//! and Korean characters (everyday words, surnames, given names, cities, the words of
//! business tables), common Russian and Ukrainian letter pairs, and the languages each
//! accented Latin letter is written in. About 6 KB in all.

use std::sync::OnceLock;

/// Frequent hanzi, simplified and traditional.
const ZH: &str = "的一是不了人我在有他这中大来上国个到说们为子和你地出道也时年得就那要下以生会自着去之过家学对可她里后小么心多天而能好都然没日于起还发成事只作当想看文无开手十用主行方又如前所本见经头面公同三已老从动两长知民样现情分将外但身些与二正理点意实关部度明力高机定问加量电回物进种法新工市业全数间第入期产位体合此其使各重相应者通常结车内路题提报变走员义信何资品比金先由北教把西特命接书区直系建强总任管化象风花保打展制政利计流平格向基术望设转少调南影质级院口思运办山统林感京界千海集服军志米五白程活师认至张百形求议城给领神斯共组切光取式音权决规色话复记安万带今克达状始更件土病效亚满世片际党受住观号别气指却注队族究速改温往类连史越收府半确社步亲根石治清引元再写热布持听德争且列选落极马投必标装深算约研积团东刘陈杨黄赵吴周徐孙朱胡郭何高罗郑梁谢宋唐许韩冯邓曹彭曾肖田董袁潘蒋蔡余杜叶程苏魏吕丁沈姚卢姜崔钟谭陆汪范廖贾夏韦付邹孟熊秦邱江尹薛闫段雷侯龙陶黎贺顾毛郝龚邵钱严戴莫孔汤伟芳娜敏静丽磊军洋勇艳杰娟涛超秀霞刚桂英华玉兰红辉斌波宁鹏飞浩宇婷雪梅琳晶颖慧佳欣怡俊鑫晨阳广州深圳津庆成都武汉杭沙岛济连厦门福肥昆哈尔滨庄原贵乌鲁木齐呼浩香港澳台湾省县镇村街楼室司限责股份银行医大户订单价格额期备注姓名性别龄职务客电话地址邮箱这來國個說們為時會著過學對裡後麼沒於還發當無開見經頭從動兩長樣現點實關問題電機進種變業區與給將總醫館數價錢買賣號碼張陳黃劉楊鄭謝郭洪廖賴葉莊呂蕭羅簡鍾遊詹顏柯翁孫偉雅婷怡君宏傑豪華美玲淑芬惠臺台灣雄竹桃園隆嘉義蘭蓮龍門東廣場備註訂單產品戶電郵縣鄉巷弄樓";

/// Frequent kanji: everyday words, surnames, given names, prefectures and cities.
const JA: &str = "日一国人年大十二本中長出三時行見月後前生五間上東四今金九入学高円子外八六下来気小七山話女北午百書先名川千水半男西電校語土木聞食車何南万毎白天母火右読友左休父雨会同事自社発者地業方新場員立開手力問代明動京目通言理体田主題意不作用度強公持野以思家世多正安院心界教文元重近考画海売知道集別物使品計死特私始朝運終台広住無真有口少町料工建空急止送切転研足究楽起着店病質待試族銀早映親験英医仕去味写字答夜音注帰古歌買悪図週室歩風紙黒花春赤青館屋色走秋夏習駅洋旅服夕借曜飲肉貸堂鳥飯勉冬昼茶弟牛魚兄犬妹姉漢佐藤鈴橋渡辺伊村林加吉松井清斎森池阿部石岡坂遠福太島竹内菅葉宮崎和増平久保桜郎健翔輝拓蓮陽悠真美愛結菜優恵智由香奈阪横浜屋札幌神戸埼玉仙静潟熊相模鹿児沖縄良沢富山梨岐阜愛知三重滋賀兵庫歳市区県株式会社様氏番号電話住所";

/// Frequent Hangul syllables: particles and endings, everyday words, surnames, given
/// names, cities and the words of business tables.
const KO: &str = "이다는의에하고을를가지기서사리로한도수자대정인어나시아일해게들전상주보부장그만와과제성구국생중동적문원우안년되니화신위경내소개금마연공무거요라계실진미회여비방오학세관행할것있없같모김박최강조윤임황송류홍양손배백허유남심노곽차민엄채천현함변염추석선설길표명기반왕옥육맹탁은편용예봉준영호훈혁재희혜숙철규태빈율건울산광충북창청포항령평택월군읍면리번층센터름별락처메날짜액량격합분류드품객문결송완료취청처리태록검색결목록페다확저닫울로서울부산대구인천광주대전세종경기강원충남전제수원성남고양용인창원청주전주천안김해포항분당일산송파강남서초마포종로중구용산영등포관악동작노원은평도봉양천구로금천도시동네아파트학교회사직원이름나이전화번호메일주소날짜금액수량가격비고합계";

/// Common letter pairs of Russian and Ukrainian, lowercase.
const CYRILLIC_PAIRS: &str = "оо ст но то на ен ов ни ра во ко ал ро ли ре ор пр ос ть ка ер ан ла ет по не од ол ва ле ит та ин ог ес ат ел ом ти ам ве де ло ми ма ль ры ны ри ся ев ем ий ой ая ые ие ки ик ви ди да ду ру ар ад ак ас ав из ив ич ей ых ым ют ят тр им ир мо кв ск ха ше че нк се ме бы бо ба го ге гр др дн же жи за зн зи ия кр кт лю мн му мы нн нт об оз ок он оп от ох оч па пе пл са св си сл см со сп су сь те ту ты уд ук ул ум ун ур ус уч фо ци чт ча чи щи ью яв як ял ям ян яс ць ці ні ві рі ті лі кі ді ій ії їв ів ьв ер ен ед ег ез ек ея аз ай ал ан ап ая бе би бл бр вн во вр вс вы га ги гл да дв де ди до дс ду дь ем ен еп ес ет жа жд же за зо иб ив иг ид из ик ил им ин ис ит иц их ич ия йс йт ка кл ко кс ку ла лс лу ля мп мс на нд не ни но нс ну нь ня ов ог од ож ой ок ол ом он оп ор ос от ош оя пи по пу ра рв рг рд ре ри ро рс ру рш сб св се ск ст сы ть тс уж ул ус фе хо цы чн чь шн щё ье ьк ьн юр ющ ят";

/// Common letter pairs of Greek, lowercase without accents.
const GREEK_PAIRS: &str = "το τα αι ου ει ησ οσ ον ην νη ια κα πο απ πα αν ερ ρα τη στ ντ με λλ λα αλ ικ κο οι ετ τι ρο ορ ση νο εν να ατ αρ πρ σε εσ ασ ισ υν ων επ ελ θη ρι λι μα κη δι δε νι μο σο ολ ακ ηκ σι υπ ημ σα ιο κε θε νε τε ργ γι γα πε λε φο ζω οπ ομ αθ δα αδ λο ανν πι ηλ ηρ ησ ωρ γο";

static GREEK: OnceLock<Vec<(char, char)>> = OnceLock::new();
static ZH_SET: OnceLock<Vec<char>> = OnceLock::new();
static JA_SET: OnceLock<Vec<char>> = OnceLock::new();
static KO_SET: OnceLock<Vec<char>> = OnceLock::new();
static PAIRS: OnceLock<Vec<(char, char)>> = OnceLock::new();

fn sorted(s: &str) -> Vec<char> {
    let mut v: Vec<char> = s.chars().collect();
    v.sort_unstable();
    v.dedup();
    v
}

pub(crate) fn common_zh(c: char) -> bool {
    ZH_SET.get_or_init(|| sorted(ZH)).binary_search(&c).is_ok()
}

pub(crate) fn common_ja(c: char) -> bool {
    JA_SET.get_or_init(|| sorted(JA)).binary_search(&c).is_ok()
}

pub(crate) fn common_ko(c: char) -> bool {
    KO_SET.get_or_init(|| sorted(KO)).binary_search(&c).is_ok()
}

fn pairs(s: &str) -> Vec<(char, char)> {
    let mut v: Vec<(char, char)> = s
        .split_whitespace()
        .filter_map(|p| {
            let mut it = p.chars();
            Some((it.next()?, it.next()?))
        })
        .collect();
    v.sort_unstable();
    v.dedup();
    v
}

pub(crate) fn common_cyrillic_pair(a: char, b: char) -> bool {
    PAIRS
        .get_or_init(|| pairs(CYRILLIC_PAIRS))
        .binary_search(&(a, b))
        .is_ok()
}

/// A Greek letter lowercased, without its accent, final sigma as `σ`.
fn greek_base(c: char) -> char {
    match c.to_lowercase().next().unwrap_or(c) {
        'ά' => 'α',
        'έ' => 'ε',
        'ή' => 'η',
        'ί' | 'ϊ' | 'ΐ' => 'ι',
        'ό' => 'ο',
        'ύ' | 'ϋ' | 'ΰ' => 'υ',
        'ώ' => 'ω',
        'ς' => 'σ',
        l => l,
    }
}

pub(crate) fn common_greek_pair(a: char, b: char) -> bool {
    GREEK
        .get_or_init(|| pairs(GREEK_PAIRS))
        .binary_search(&(greek_base(a), greek_base(b)))
        .is_ok()
}

/// Vowels of Russian and Ukrainian, lowercase.
pub(crate) fn cyrillic_vowel(c: char) -> bool {
    matches!(
        c,
        'а' | 'е' | 'ё' | 'и' | 'о' | 'у' | 'ы' | 'э' | 'ю' | 'я' | 'і' | 'ї' | 'є'
    )
}

/// Letters rare in Russian text, and the letters only Serbian and Macedonian use.
pub(crate) fn rare_cyrillic(c: char) -> bool {
    let l = c.to_lowercase().next().unwrap_or(c);
    matches!(
        l,
        'ъ' | 'щ'
            | 'э'
            | 'ю'
            | 'ф'
            | 'ц'
            | 'ё'
            | 'ђ'
            | 'ј'
            | 'љ'
            | 'њ'
            | 'ћ'
            | 'џ'
            | 'ѓ'
            | 'ќ'
            | 'ѕ'
            | 'ў'
    )
}

const FR: u32 = 1;
const DE: u32 = 1 << 1;
const ES: u32 = 1 << 2;
const PT: u32 = 1 << 3;
const IT: u32 = 1 << 4;
const CA: u32 = 1 << 5;
const NL: u32 = 1 << 6;
const DA: u32 = 1 << 7;
const SV: u32 = 1 << 8;
const FI: u32 = 1 << 9;
const IS: u32 = 1 << 10;
const ET: u32 = 1 << 11;
const PL: u32 = 1 << 12;
const CS: u32 = 1 << 13;
const SK: u32 = 1 << 14;
const HU: u32 = 1 << 15;
const RO: u32 = 1 << 16;
const HR: u32 = 1 << 17;
const TR: u32 = 1 << 18;
const LT: u32 = 1 << 19;
const LV: u32 = 1 << 20;
const VI: u32 = 1 << 21;
const SQ: u32 = 1 << 22;

/// The languages (one bit each) that write the accented Latin letter `c`; 0 for a
/// letter no common language uses.
pub(crate) fn latin_languages(c: char) -> u32 {
    if c == 'İ' {
        return TR;
    }
    match c.to_lowercase().next().unwrap_or(c) {
        'à' => FR | PT | IT | CA,
        'á' => ES | PT | IS | CS | SK | HU | NL,
        'â' => FR | PT | RO | TR,
        'ã' => PT,
        'ä' => DE | SV | FI | ET | SK,
        'å' => DA | SV | FI,
        'æ' => DA | IS,
        'ç' => FR | PT | CA | TR | SQ,
        'è' => FR | IT | CA | NL,
        'é' => FR | ES | PT | IT | CA | NL | DA | SV | IS | CS | SK | HU | DE,
        'ê' => FR | PT,
        'ë' => FR | NL | SQ,
        'ì' => IT,
        'í' => ES | PT | IT | CA | IS | CS | SK | HU,
        'î' => FR | RO | TR | IT,
        'ï' => FR | CA | NL,
        'ð' => IS,
        'ñ' => ES,
        'ò' => IT | CA,
        'ó' => ES | PT | IT | CA | IS | PL | CS | SK | HU,
        'ô' => FR | PT | SK,
        'õ' => PT | ET,
        'ö' => DE | SV | FI | IS | ET | HU | TR | NL,
        'ø' => DA,
        'ù' => FR | IT,
        'ú' => ES | PT | IT | CA | IS | CS | SK | HU,
        'û' => FR | TR,
        'ü' => DE | ES | CA | HU | TR | ET | NL | FR,
        'ý' => IS | CS | SK,
        'þ' => IS,
        'ÿ' => FR,
        'ß' => DE,
        'œ' => FR,
        'ą' | 'ę' => PL | LT,
        'ć' => PL | HR,
        'ł' | 'ń' | 'ś' | 'ź' | 'ż' => PL,
        'č' => CS | SK | HR | LT | LV,
        'ď' | 'ň' | 'ť' => CS | SK,
        'ě' | 'ř' | 'ů' => CS,
        'š' | 'ž' => CS | SK | HR | LT | LV | ET | FI,
        'ĺ' | 'ľ' | 'ŕ' => SK,
        'ő' | 'ű' => HU,
        'ă' => RO | VI,
        'ș' | 'ț' | 'ţ' => RO,
        'ş' => RO | TR,
        'ğ' | 'ı' => TR,
        'đ' => HR | VI,
        'ė' | 'į' | 'ų' => LT,
        'ū' => LT | LV,
        'ā' | 'ē' | 'ī' | 'ģ' | 'ķ' | 'ļ' | 'ņ' => LV,
        'ơ' | 'ư' => VI,
        _ => 0,
    }
}

/// Points for an accented Latin letter: 0 for the letters of the most written
/// languages, less for rarer ones, least for letters no common language uses.
pub(crate) fn latin_weight(c: char) -> f32 {
    if c == 'İ' {
        return 0.0;
    }
    match c.to_lowercase().next().unwrap_or(c) {
        'ğ' | 'ş' | 'ı' => 0.0,
        'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' | 'æ' | 'ç' | 'è' | 'é' | 'ê' | 'ë' | 'ì' | 'í' | 'î'
        | 'ï' | 'ñ' | 'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'ø' | 'ù' | 'ú' | 'û' | 'ü' | 'ß' => {
            0.0
        }
        'ł' | 'ż' | 'ś' | 'ć' | 'ń' | 'ą' | 'ę' | 'ź' | 'č' | 'š' | 'ž' | 'ř' | 'ě' | 'ů' | 'ő'
        | 'ű' | 'ș' | 'ț' | 'ă' | 'đ' | 'œ' | 'ė' | 'ū' | 'ī' | 'ā' | 'ē' | 'ň' | 'ď' | 'ť' => {
            0.0
        }
        'ÿ' => -0.5,
        'ý' => -1.0,
        'þ' | 'ð' => -1.5,
        _ if latin_languages(c) != 0 => -1.0,
        _ => -2.0,
    }
}
