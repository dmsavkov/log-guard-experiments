from typing import Literal

from pydantic import BaseModel, Field


class CriterionScore(BaseModel):
    score: int = Field(ge=0, le=3)
    feedback: str = Field(max_length=500)


class JudgeReport(BaseModel):
    time_to_read: CriterionScore
    concision: CriterionScore
    faithfulness: CriterionScore
    error_coverage: CriterionScore
    completeness: CriterionScore
    overall_score: int = Field(ge=0, le=15)
    verdict: Literal["Excellent", "Good", "Needs Improvement", "Poor"]
    verdict_summary: str = Field(max_length=400)
