//! Every candidate encoding detected from a short table of names and cities, the shape
//! of the CSV exports that came out garbled before.

use oa_charset::{decode, encoding_rs as e, Encoding, Method};

const SAMPLES: &[(&Encoding, &str)] = &[
    (
        e::WINDOWS_1251,
        "id,name,city\n1,Иван Петров,Москва\n2,Анна Смирнова,Санкт-Петербург\n",
    ),
    (
        e::KOI8_R,
        "id,name,city\n1,Иван Петров,Москва\n2,Анна Смирнова,Санкт-Петербург\n",
    ),
    (
        e::KOI8_U,
        "id,name,city\n1,Тарас Шевченко,Київ\n2,Олена Коваль,Львів\n",
    ),
    (
        e::EUC_JP,
        "id,name,city\n1,田中太郎,東京\n2,鈴木花子,大阪\n3,佐藤健,横浜\n",
    ),
    (
        e::SHIFT_JIS,
        "id,name,city\n1,田中太郎,東京\n2,鈴木花子,大阪\n3,佐藤健,横浜\n",
    ),
    (
        e::GBK,
        "id,name,city\n1,张伟,北京\n2,李娜,上海\n3,王芳,广州\n",
    ),
    (
        e::BIG5,
        "id,name,city\n1,陳大文,臺北\n2,林美玲,高雄\n3,黃志明,台中\n",
    ),
    (
        e::EUC_KR,
        "id,name,city\n1,홍길동,서울\n2,김민수,부산\n3,이영희,대구\n",
    ),
    (
        e::WINDOWS_1250,
        "id,name,city\n1,Paweł Kowalski,Łódź\n2,Jiří Dvořák,Brno\n3,Zsófia Kovács,Győr\n",
    ),
    (
        e::WINDOWS_1252,
        "id,name,city\n1,Hans Müller,Köln\n2,João Silva,São Paulo\n3,Søren Ødegård,Århus\n",
    ),
    (
        e::WINDOWS_1253,
        "id,name,city\n1,Γιώργος Παπαδόπουλος,Αθήνα\n2,Μαρία Νικολάου,Θεσσαλονίκη\n",
    ),
    (
        e::WINDOWS_1254,
        "id,name,city\n1,Mehmet Yılmaz,İstanbul\n2,Ayşe Öztürk,İzmir\n3,Emre Doğan,Ankara\n",
    ),
    (
        e::WINDOWS_1255,
        "id,name,city\n1,דוד כהן,תל אביב\n2,שרה לוי,ירושלים\n",
    ),
    (
        e::WINDOWS_1256,
        "id,name,city\n1,محمد علي,القاهرة\n2,فاطمة حسن,بيروت\n",
    ),
    (
        e::WINDOWS_874,
        "id,name,city\n1,สมชาย ใจดี,กรุงเทพ\n2,สุดา แสงทอง,เชียงใหม่\n",
    ),
];

#[test]
fn every_candidate_reads_its_own_table() {
    let mut bad = Vec::new();
    for (enc, text) in SAMPLES {
        let (bytes, _, unmappable) = enc.encode(text);
        assert!(!unmappable, "{} cannot encode the sample", enc.name());
        let d = decode(&bytes, None, None).unwrap();
        let dec = d.decision.unwrap();
        eprintln!(
            "{:>14} -> {:>14} margin {:6.2} runner {:?}",
            enc.name(),
            dec.name(),
            dec.margin,
            dec.runner_up.map(|e| e.name())
        );
        if d.text != *text {
            bad.push(format!(
                "{}: read as {}: {}",
                enc.name(),
                dec.name(),
                d.text
            ));
        } else if dec.is_ambiguous() {
            bad.push(format!(
                "{}: ambiguous with {:?}",
                enc.name(),
                dec.runner_up.map(|e| e.name())
            ));
        }
        assert_eq!(dec.method, Method::Detected);
    }
    assert!(bad.is_empty(), "{bad:#?}");
}
