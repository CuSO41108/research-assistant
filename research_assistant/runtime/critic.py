from research_assistant.schemas import Claim, Gap
from research_assistant.runtime.state import ResearchState


class ResearchCritic:
    def critique(self, state: ResearchState) -> list[Gap]:
        gaps: list[Gap] = []

        if not state.evidence:
            gaps.append(
                Gap(
                    question=state.topic,
                    reason="No local evidence has been collected yet.",
                )
            )
            return gaps

        covered_questions = {
            item.question
            for item in state.evidence
            if item.text.strip()
        }
        for question in state.subquestions:
            if question not in covered_questions:
                gaps.append(
                    Gap(
                        question=question,
                        reason="No selected evidence directly answers this subquestion.",
                    )
                )

        for claim in state.claims:
            if not self.claim_is_supported(claim, state):
                gaps.append(
                    Gap(
                        question=claim.text,
                        reason="Claim has no valid supporting evidence id.",
                    )
                )

        return gaps

    def can_finish(self, state: ResearchState) -> bool:
        if not state.evidence or not state.claims:
            return False
        return all(self.claim_is_supported(claim, state) for claim in state.claims)

    def claim_is_supported(self, claim: Claim, state: ResearchState) -> bool:
        evidence_ids = {item.id for item in state.evidence}
        return bool(claim.evidence_ids) and all(
            evidence_id in evidence_ids for evidence_id in claim.evidence_ids
        )
