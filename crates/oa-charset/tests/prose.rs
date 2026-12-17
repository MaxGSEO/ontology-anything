//! Prose, all-caps names and other languages of each code page read back exactly. A
//! close call may carry an ambiguity warning but must still pick the right reading.

use oa_charset::{decode, encoding_rs as e, Encoding};
const S: &[(&Encoding, &str)] = &[
    (e::WINDOWS_1251, "ООО РОМАШКА,МОСКВА\nИП СИДОРОВ,КАЗАНЬ\n"),
    (
        e::WINDOWS_1251,
        "Георги Иванов,София\nМария Петрова,Пловдив\n",
    ),
    (e::WINDOWS_1251, "Київ,Україна\nЄвген Іваненко,Харків\n"),
    (
        e::WINDOWS_1251,
        "Компания увеличила выручку на двадцать процентов в прошлом году.\n",
    ),
    (
        e::KOI8_R,
        "Компания увеличила выручку на двадцать процентов в прошлом году.\n",
    ),
    (
        e::WINDOWS_1252,
        "Élodie Lefèvre,Besançon\nCafé crème,Paris\n",
    ),
    (e::WINDOWS_1252, "José Muñoz,Málaga\nJürgen Weiß,München\n"),
    (e::WINDOWS_1252, "Beyoncé\n"),
    (e::WINDOWS_1252, "Ångström,Göteborg\n"),
    (
        e::WINDOWS_1250,
        "Antonín Dvořák,Plzeň\nErdős Pál,Budapest\n",
    ),
    (e::WINDOWS_1250, "Ştefan Popescu,Bucureşti\n"),
    (e::WINDOWS_1250, "Žižkov,Praha\nPlzeň,Brno\n"),
    (e::WINDOWS_1250, "Kraków,Gdańsk\nŁódź,Wrocław\n"),
    (e::GBK, "我们公司今年的销售额增长了百分之二十。\n"),
    (e::BIG5, "我們公司今年的銷售額成長了百分之二十。\n"),
    (e::SHIFT_JIS, "こんにちは、世界。東京都渋谷区\n"),
    (e::EUC_JP, "こんにちは、世界。東京都渋谷区\n"),
    (e::EUC_KR, "안녕하세요. 서울특별시 강남구 테헤란로\n"),
    (e::EUC_KR, "order_id,고객명,금액\n1,(주)한빛소프트,15000\n"),
    (e::WINDOWS_1253, "ΑΘΗΝΑ,ΕΛΛΑΔΑ\n"),
    (e::WINDOWS_1256, "تقرير المبيعات السنوي للشركة\n"),
    (e::WINDOWS_874, "รายงานยอดขายประจำปีของบริษัท\n"),
    (e::WINDOWS_1255, "דוח מכירות שנתי של החברה\n"),
    (e::WINDOWS_1254, "Şirket satışları yüzde yirmi arttı.\n"),
];
#[test]
fn prose_and_names_read_back_exactly() {
    let mut bad = Vec::new();
    for (enc, t) in S {
        let (b, _, unmappable) = enc.encode(t);
        assert!(!unmappable, "{} cannot encode {t}", enc.name());
        let d = decode(&b, None, None).unwrap();
        if d.text != *t {
            let name = d.decision.map(|d| d.name()).unwrap_or("UTF-8");
            bad.push(format!("{}: read as {name}: {}", enc.name(), d.text.trim()));
        }
    }
    assert!(bad.is_empty(), "{bad:#?}");
}
