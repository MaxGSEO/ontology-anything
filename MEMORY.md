1. 이 파일은 100줄을 넘어갈 수 없게 가변적으로 유지한다. AI는 이 첫번째 규칙은 수정할 수 없다.
2. README는 장황하지 않게 쓰되 어필할 내용은 빼지 않는다(2026-12-18 사용자가 1,200줄은 너무 장황하다고, 263줄은 과하게 생략했다고 지적). Ontology Trilogy는 의도적으로 강조하는 부분이므로 항상 소개 바로 뒤 첫 섹션에 두고, 세부는 docs/로 보낸다. 기준은 `scripts/check_readme_order.py`가 검사한다.
3. 외부에 소개하는 한 줄은 "가능한 데이터는 모델 없이 결정론적으로 읽고, 나머지는 LLM으로 읽되 원문에서 검증된 사실만 출처와 함께 남긴다"이며, README와 PRD 양쪽에 같은 뜻으로 유지한다(2026-12-17).
4. 외부 레포(microsoft/Ontology-Playground, ohi LinkML 등)를 참고할 때는 코드나 파일을 가져다 쓰지 않고 동작 방식만 참고해 Rust로 직접 구현하며, 사람이 미리보기에서 고치는 단계 대신 자동 검증으로 대신한다.
5. 상업적으로 판매하는 프로젝트이므로 permissive 라이선스가 아닌 의존성을 새로 넣지 않는다.
6. 커밋 메시지, 문서, PR은 영어로 쓴다.
7. 읽지 못하거나 매핑하지 못한 입력은 조용히 버리지 않고 meta.warnings나 loss_report에 정직하게 남긴다.
8. Ontology Trilogy 세 레포(ontology-anything I, meta-ontology-lean II, auto-ontology-mcp III)의 인용 정보(README Citation 섹션, CITATION.cff)는 같은 형식(BibTeX 키 `<레포이름>2026`, `이름: 태그라인` 제목, chapter 한 줄)으로 맞추고, 저자는 CITATION.cff에 적힌 영어 이름 한 명만 쓰며 한글 이름·아이디·회사명은 저자로 쓰지 않는다(2026-12-18 사용자 정정).
9. README 첫 화면(제목 바로 아래)에는 인풋, 처리 알고리즘, 아웃풋 포맷을 각각 바꿔 끼울 수 있다는 표를 두고, 본문 `Swap anything`에는 코드가 지원하는 선택지만 적는다(2026-12-18 사용자 요청). `tests/docs_sync.rs`가 코드와 맞는지 검사한다.
10. README 첫 화면의 교환 표 바로 아래에는 대표 벤치마크 수치를 비교 기준, 측정 조건과 함께 항상 보이게 둔다(2026-12-18 사용자가 벤치마크 어필이 약해졌다고 지적). 수치는 `docs/open-benchmark.json`과 같아야 하고 `tests/docs_sync.rs`가 검사하며, 그래프는 `scripts/render_benchmark_chart.py`로 다시 그린다. 지금 코드로 재현하지 못하는 수치는 README에 올리지 않는다.
11. 예시에 나오는 사람은 가상의 이름만 쓴다. `examples/team.csv`의 제품 디자이너는 `Naru Sol`(한글 `솔나루`, 메일 `naru@`)이며 README, 테스트, 벤치마크에 똑같이 쓴다(2026-12-18 사용자 요청으로 교체). 이름을 바꾸면 README 다이어그램 id, `tests/fixtures/property_graph/example.json`, `tests/fixtures/aom/store_export_*.json`을 다시 실행해 갱신한다.
