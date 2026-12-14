# battery-soh-agent

공개 배터리 노화 데이터 위에서 동작하는 진단 보조 Agent 프로토타입. 사용자의 질문을 받아 SQL 조회, SOH 예측, 문서 검색 중 필요한 도구를 골라 실행하고 근거와 함께 답한다.

## 구성

| 구성 요소 | 내용 |
|---|---|
| 데이터 | NASA PCoE 배터리 노화 데이터(B0005, B0006, B0007, B0018)를 사이클 단위로 가공해 DuckDB에 적재 |
| 예측 모델 | 방전 시작 후 300~600초 구간의 전압 강하를 입력으로 하는 GP 회귀. 셀 간 분산을 반영한 95% 예측 구간 제공, 배터리 단위 분할로 검증 |
| 문서 검색 | `docs/` 마크다운을 절 단위로 분할해 Azure OpenAI 임베딩으로 검색 |
| Agent | LangGraph StateGraph. LLM 노드와 도구 노드를 오가는 단일 Agent |
| 평가 | `eval/cases.yaml` 평가셋으로 도구 선택 정확도와 답변 정확도를 분리 채점 |
| 품질 관리 | pytest 11개, GitHub Actions CI. LLM 없이 실행되도록 가짜 LLM 주입 |

```
질문 → [llm] ─ 도구 호출 ─→ [tools: query_cycles | predict_soh | search_docs]
          ↑__________________________|
          └─ 도구 호출 없음 → 답변
```

## 실행

```bash
pip install -r requirements.txt && pip install -e .
cp .env.example .env                               # Azure OpenAI 값 입력
python -m soh_agent.data data data/cycles.duckdb   # data/에 cleaned_dataset 폴더 또는 B00xx.mat 배치 후 실행
python -m soh_agent.model data/cycles.duckdb       # 기준 모델과 개선 모델 교차검증 비교
python -m soh_agent.cli "B0006의 SOH가 0.7 아래로 내려간 첫 사이클은?"
python -m soh_agent.evaluate eval/cases.yaml baseline   # 결과는 eval/results/baseline.json에 저장
pytest -q
```

## 결과

<!-- 실제 데이터로 실행한 뒤 채운다 -->

| 항목 | 값 |
|---|---|
| GP RMSE (배터리 단위 교차검증) | |
| 95% 구간 포함률 | |
| 도구 선택 정확도 | |
| 답변 정확도 | |

## 한계

<!-- 평가에서 확인된 실패 사례와 원인을 적는다 -->
