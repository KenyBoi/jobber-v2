# Documentation Score Calculator Unit Test Cases

## Test File

`test_documentation_score_calculator.py`

## Test Purpose

This module tests the documentation score calculator for AlgoTrendy v6, which computes a weighted documentation quality score based on four components:
- Coverage (40%): Percentage of high-ROI findings documented
- Recency (30%): Freshness of documentation based on days since last update
- Evidence (20%): Average evidence URLs per finding vs target (10 URLs = 100%)
- Clarity (10%): Discoverability score based on README, index, research brief presence

## Test Cases Overview

| Case ID | Feature Description | Test Type |
|---------|---------------------|-----------|
| COV-01 | Empty status list returns zero score | Edge Case |
| COV-02 | All findings documented returns 100% | Positive Test |
| COV-03 | No findings documented returns 0% | Edge Case |
| COV-04 | Partial documentation returns correct percentage | Positive Test |
| COV-05 | Count tracking is accurate | Positive Test |
| REC-01 | Empty status list returns zero score | Edge Case |
| REC-02 | Fresh documentation (0 days) returns 100% | Positive Test |
| REC-03 | Week-old documentation returns ~90% | Positive Test |
| REC-04 | Month-old documentation returns ~70% | Positive Test |
| REC-05 | 90-day-old documentation returns ~40% | Positive Test |
| REC-06 | 180+ day old documentation returns 10% | Edge Case |
| REC-07 | No documented findings returns neutral 50% | Edge Case |
| REC-08 | Mixed recency calculates correct average | Positive Test |
| EVI-01 | Empty status list returns zero score | Edge Case |
| EVI-02 | Full evidence (10 URLs) returns 100% | Positive Test |
| EVI-03 | No evidence returns 0% | Edge Case |
| EVI-04 | Partial evidence returns correct percentage | Positive Test |
| EVI-05 | Over-target evidence caps at 100% | Boundary Test |
| CLR-01 | Empty status list returns zero score | Edge Case |
| CLR-02 | No documented findings returns 0% | Edge Case |
| CLR-03 | README presence adds 40 points | Positive Test |
| CLR-04 | Index presence adds 20 points | Positive Test |
| CLR-05 | Research brief presence adds 30 points | Positive Test |
| CLR-06 | Integration checklist adds 10 points | Positive Test |
| CLR-07 | Full clarity (all components) returns 100% | Positive Test |
| CLR-08 | Mixed clarity across findings calculates average | Positive Test |
| INT-01 | ScoreBreakdown total_score calculation | Integration Test |
| INT-02 | DocumentationStatus.is_documented logic | Integration Test |
| INT-03 | DocumentationStatus.clarity_score property | Integration Test |
| INT-04 | Finding.evidence_url_list parsing | Integration Test |
| INT-05 | Weighted score calculation accuracy | Integration Test |

## Detailed Test Steps

### COV-01: Empty status list returns zero score

**Test Purpose**: Verify calculate_coverage_score handles empty input gracefully

**Test Data Preparation**:
- Create empty list of DocumentationStatus objects

**Test Steps**:
1. Call calculate_coverage_score with empty list
2. Verify returned tuple

**Expected Results**:
- Returns (0.0, 0, 0) - score, documented count, total count

---

### COV-02: All findings documented returns 100%

**Test Purpose**: Verify 100% coverage when all findings are documented

**Test Data Preparation**:
- Create 3 DocumentationStatus objects with is_documented=True

**Test Steps**:
1. Set in_readme=True for all statuses
2. Call calculate_coverage_score
3. Verify score is 100.0

**Expected Results**:
- Returns (100.0, 3, 3)

---

### COV-03: No findings documented returns 0%

**Test Purpose**: Verify 0% coverage when no findings are documented

**Test Data Preparation**:
- Create 3 DocumentationStatus objects with no documentation

**Test Steps**:
1. Create statuses with in_readme=False and has_research_brief=False
2. Call calculate_coverage_score
3. Verify score is 0.0

**Expected Results**:
- Returns (0.0, 0, 3)

---

### COV-04: Partial documentation returns correct percentage

**Test Purpose**: Verify partial coverage calculation

**Test Data Preparation**:
- Create 4 DocumentationStatus objects, 2 documented

**Test Steps**:
1. Set in_readme=True for 2 of 4 statuses
2. Call calculate_coverage_score
3. Verify score is 50.0

**Expected Results**:
- Returns (50.0, 2, 4)

---

### COV-05: Count tracking is accurate

**Test Purpose**: Verify documented and total counts are accurate

**Test Data Preparation**:
- Create 5 DocumentationStatus objects with mixed documentation

**Test Steps**:
1. Set various documentation states
2. Call calculate_coverage_score
3. Verify documented count matches expected

**Expected Results**:
- documented count matches count of is_documented=True statuses
- total count matches length of list

---

### REC-01: Empty status list returns zero score

**Test Purpose**: Verify calculate_recency_score handles empty input

**Test Data Preparation**:
- Create empty list

**Test Steps**:
1. Call calculate_recency_score with empty list
2. Verify returns 0.0

**Expected Results**:
- Returns 0.0

---

### REC-02: Fresh documentation (0 days) returns 100%

**Test Purpose**: Verify freshest documentation gets maximum score

**Test Data Preparation**:
- Create DocumentationStatus with days_since_update=0

**Test Steps**:
1. Create status with in_readme=True, last_updated=now, days_since_update=0
2. Call calculate_recency_score
3. Verify score is 100.0

**Expected Results**:
- Returns 100.0

---

### REC-03: Week-old documentation returns ~90%

**Test Purpose**: Verify 7-day decay formula

**Test Data Preparation**:
- Create DocumentationStatus with days_since_update=7

**Test Steps**:
1. Create documented status with days_since_update=7
2. Call calculate_recency_score
3. Verify score is approximately 90.0 (within tolerance)

**Expected Results**:
- Returns score between 88.0 and 92.0

---

### REC-04: Month-old documentation returns ~70%

**Test Purpose**: Verify 30-day decay formula

**Test Data Preparation**:
- Create DocumentationStatus with days_since_update=30

**Test Steps**:
1. Create documented status with days_since_update=30
2. Call calculate_recency_score
3. Verify score is approximately 70.0 (within tolerance)

**Expected Results**:
- Returns score between 68.0 and 72.0

---

### REC-05: 90-day-old documentation returns ~40%

**Test Purpose**: Verify 90-day decay formula

**Test Data Preparation**:
- Create DocumentationStatus with days_since_update=90

**Test Steps**:
1. Create documented status with days_since_update=90
2. Call calculate_recency_score
3. Verify score is approximately 40.0 (within tolerance)

**Expected Results**:
- Returns score between 38.0 and 42.0

---

### REC-06: 180+ day old documentation returns 10%

**Test Purpose**: Verify minimum recency score floor

**Test Data Preparation**:
- Create DocumentationStatus with days_since_update=365

**Test Steps**:
1. Create documented status with days_since_update=365
2. Call calculate_recency_score
3. Verify score is 10.0

**Expected Results**:
- Returns 10.0

---

### REC-07: No documented findings returns neutral 50%

**Test Purpose**: Verify neutral score when nothing documented but findings exist

**Test Data Preparation**:
- Create DocumentationStatus with is_documented=False

**Test Steps**:
1. Create undocumented status
2. Call calculate_recency_score
3. Verify score is 50.0 (neutral)

**Expected Results**:
- Returns 50.0

---

### REC-08: Mixed recency calculates correct average

**Test Purpose**: Verify average calculation across multiple findings

**Test Data Preparation**:
- Create multiple DocumentationStatus with varying days_since_update

**Test Steps**:
1. Create 2 documented statuses: one at 0 days, one at 14 days
2. Call calculate_recency_score
3. Verify score is average of individual scores

**Expected Results**:
- Returns average based on avg_days=7

---

### EVI-01: Empty status list returns zero score

**Test Purpose**: Verify calculate_evidence_score handles empty input

**Test Data Preparation**:
- Create empty list

**Test Steps**:
1. Call calculate_evidence_score with empty list
2. Verify returns 0.0

**Expected Results**:
- Returns 0.0

---

### EVI-02: Full evidence (10 URLs) returns 100%

**Test Purpose**: Verify maximum evidence score at target

**Test Data Preparation**:
- Create DocumentationStatus with evidence_completeness=100.0

**Test Steps**:
1. Create status with evidence_count=10, evidence_completeness=100.0
2. Call calculate_evidence_score
3. Verify score is 100.0

**Expected Results**:
- Returns 100.0

---

### EVI-03: No evidence returns 0%

**Test Purpose**: Verify zero evidence score

**Test Data Preparation**:
- Create DocumentationStatus with evidence_completeness=0.0

**Test Steps**:
1. Create status with evidence_count=0, evidence_completeness=0.0
2. Call calculate_evidence_score
3. Verify score is 0.0

**Expected Results**:
- Returns 0.0

---

### EVI-04: Partial evidence returns correct percentage

**Test Purpose**: Verify partial evidence calculation

**Test Data Preparation**:
- Create DocumentationStatus with 5 evidence URLs (50%)

**Test Steps**:
1. Create status with evidence_completeness=50.0
2. Call calculate_evidence_score
3. Verify score is 50.0

**Expected Results**:
- Returns 50.0

---

### EVI-05: Over-target evidence caps at 100%

**Test Purpose**: Verify evidence score caps at 100% even with >10 URLs

**Test Data Preparation**:
- Create DocumentationStatus with 15 evidence URLs

**Test Steps**:
1. Create status with evidence_count=15, evidence_completeness=100.0 (capped)
2. Call calculate_evidence_score
3. Verify score is 100.0

**Expected Results**:
- Returns 100.0

---

### CLR-01: Empty status list returns zero score

**Test Purpose**: Verify calculate_clarity_score handles empty input

**Test Data Preparation**:
- Create empty list

**Test Steps**:
1. Call calculate_clarity_score with empty list
2. Verify returns 0.0

**Expected Results**:
- Returns 0.0

---

### CLR-02: No documented findings returns 0%

**Test Purpose**: Verify zero clarity when nothing documented

**Test Data Preparation**:
- Create DocumentationStatus with is_documented=False

**Test Steps**:
1. Create undocumented status
2. Call calculate_clarity_score
3. Verify score is 0.0

**Expected Results**:
- Returns 0.0

---

### CLR-03: README presence adds 40 points

**Test Purpose**: Verify README contribution to clarity

**Test Data Preparation**:
- Create DocumentationStatus with in_readme=True only

**Test Steps**:
1. Create status with in_readme=True, no other documentation
2. Verify clarity_score property is 40.0

**Expected Results**:
- clarity_score is 40.0

---

### CLR-04: Index presence adds 20 points

**Test Purpose**: Verify index contribution to clarity

**Test Data Preparation**:
- Create DocumentationStatus with in_readme=True, in_index=True

**Test Steps**:
1. Create status with README + index
2. Verify clarity_score property is 60.0

**Expected Results**:
- clarity_score is 60.0

---

### CLR-05: Research brief presence adds 30 points

**Test Purpose**: Verify research brief contribution to clarity

**Test Data Preparation**:
- Create DocumentationStatus with has_research_brief=True only

**Test Steps**:
1. Create status with has_research_brief=True only
2. Verify clarity_score property is 30.0

**Expected Results**:
- clarity_score is 30.0

---

### CLR-06: Integration checklist adds 10 points

**Test Purpose**: Verify integration checklist contribution to clarity

**Test Data Preparation**:
- Create DocumentationStatus with all components

**Test Steps**:
1. Create status with README + index + brief + checklist
2. Verify clarity_score property is 100.0

**Expected Results**:
- clarity_score is 100.0

---

### CLR-07: Full clarity (all components) returns 100%

**Test Purpose**: Verify maximum clarity score

**Test Data Preparation**:
- Create DocumentationStatus with all documentation components

**Test Steps**:
1. Create status with all four components True
2. Call calculate_clarity_score
3. Verify score is 100.0

**Expected Results**:
- Returns 100.0

---

### CLR-08: Mixed clarity across findings calculates average

**Test Purpose**: Verify average calculation across multiple findings

**Test Data Preparation**:
- Create multiple DocumentationStatus with varying clarity

**Test Steps**:
1. Create 2 documented statuses with clarity_score 40 and 100
2. Call calculate_clarity_score
3. Verify score is average (70.0)

**Expected Results**:
- Returns 70.0

---

### INT-01: ScoreBreakdown total_score calculation

**Test Purpose**: Verify weighted total calculation in ScoreBreakdown

**Test Data Preparation**:
- Create ScoreBreakdown with known weighted values

**Test Steps**:
1. Create ScoreBreakdown with weighted values: 20, 15, 10, 5
2. Access total_score property
3. Verify equals sum (50.0)

**Expected Results**:
- total_score is 50.0

---

### INT-02: DocumentationStatus.is_documented logic

**Test Purpose**: Verify is_documented property logic

**Test Data Preparation**:
- Create various DocumentationStatus combinations

**Test Steps**:
1. Test in_readme=True, has_research_brief=False -> True
2. Test in_readme=False, has_research_brief=True -> True
3. Test both False -> False
4. Test both True -> True

**Expected Results**:
- is_documented returns True if either in_readme OR has_research_brief is True

---

### INT-03: DocumentationStatus.clarity_score property

**Test Purpose**: Verify clarity_score calculation caps at 100

**Test Data Preparation**:
- Create DocumentationStatus with all components

**Test Steps**:
1. Create status with all four components True
2. Verify clarity_score is capped at 100.0

**Expected Results**:
- clarity_score is min(100.0, sum_of_components)

---

### INT-04: Finding.evidence_url_list parsing

**Test Purpose**: Verify pipe-delimited URL parsing

**Test Data Preparation**:
- Create Finding with various evidence_urls formats

**Test Steps**:
1. Test empty string -> empty list
2. Test single URL -> list with 1 item
3. Test "url1|url2|url3" -> list with 3 items
4. Test URLs with whitespace -> stripped items

**Expected Results**:
- Correctly parses pipe-delimited URLs
- Handles edge cases (empty, whitespace)

---

### INT-05: Weighted score calculation accuracy

**Test Purpose**: Verify final weighted score formula

**Test Data Preparation**:
- Create statuses with known scores for each component

**Test Steps**:
1. Create statuses that yield known raw scores
2. Calculate expected weighted scores manually
3. Verify ScoreBreakdown matches expected values

**Expected Results**:
- coverage_weighted = (coverage_raw / 100) * 40
- recency_weighted = (recency_raw / 100) * 30
- evidence_weighted = (evidence_raw / 100) * 20
- clarity_weighted = (clarity_raw / 100) * 10

---

## Test Considerations

### Mock Strategy
- DocumentationStatus and Finding dataclasses can be constructed directly for unit tests
- No database mocking needed for core calculation functions
- File system mocking only needed for scan_* functions (not in scope for unit tests)

### Boundary Conditions
- Empty input lists for all calculation functions
- Zero values (0 days, 0 evidence, 0 documented)
- Maximum values (100% coverage, 10+ evidence URLs, 0 days old)
- Negative edge cases (days_since_update < 0 shouldn't occur but handle gracefully)

### Floating Point Precision
- Use pytest.approx() for floating point comparisons
- Tolerance of 0.01 for percentage comparisons
- Tolerance of 2.0 for recency decay calculations (formula approximations)

### Asynchronous Operations
- All calculation functions are synchronous
- No async testing considerations
