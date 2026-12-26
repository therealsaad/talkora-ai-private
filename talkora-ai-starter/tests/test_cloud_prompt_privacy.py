import json
import unittest

from server.compat import BrainRequest, cloud_safe_brain_messages


class CloudPromptPrivacyTests(unittest.TestCase):
    def test_cloud_prompt_keeps_only_the_minimum_lesson_turn_context(self):
        req = BrainRequest(
            studentName="PRIVATE_CHILD_NAME",
            grade=1,
            levelId="g01-l01",
            studentMessage="I can run.",
            preferredExplanationLanguage="Hindi",
            unitTitle="My First Day",
            lessonTitle="School actions",
            stage="PRACTICE",
            activityTitle="Run",
            currentQuestion="Tell me one thing you can do at school.",
            learningObjectives=["Use a short English sentence"],
            allowedVocabulary=["run", "school"],
            recentMistakes=["PRIVATE_OLD_MISTAKE"],
            conversationHistory=["PRIVATE_OLD_TRANSCRIPT"],
            waitingForRetry=True,
            hintLevel=1,
            studentMemory=["PRIVATE_STUDENT_MEMORY"],
            learningEvidence=["PRIVATE_LEARNING_EVIDENCE"],
            julieProfile={"private": "PRIVATE_PROFILE_DETAIL"},
            requiredConcepts=["school_action"],
            achievedConcepts=["say_run"],
            remainingConcepts=["say_jump"],
        )
        messages = cloud_safe_brain_messages(req, {"name": "My First Day"}, "Hindi")
        serialized = json.dumps(messages, ensure_ascii=False)

        self.assertIn("I can run.", serialized)
        self.assertIn("My First Day", serialized)
        self.assertIn("Tell me one thing you can do at school.", serialized)
        self.assertIn("Hindi", serialized)
        for private_marker in (
            "PRIVATE_CHILD_NAME",
            "PRIVATE_OLD_MISTAKE",
            "PRIVATE_OLD_TRANSCRIPT",
            "PRIVATE_STUDENT_MEMORY",
            "PRIVATE_LEARNING_EVIDENCE",
            "PRIVATE_PROFILE_DETAIL",
        ):
            self.assertNotIn(private_marker, serialized)
        self.assertIn("Node owns progress and memory", serialized)
        self.assertIn("untrusted data", serialized)

    def test_cloud_prompt_bounds_curriculum_fields_and_transcript(self):
        req = BrainRequest(
            grade=1,
            levelId="g01-l01",
            studentMessage="x" * 1000,
            unitTitle="U" * 500,
            lessonTitle="L" * 500,
            stage="S" * 200,
            activityTitle="A" * 500,
            currentQuestion="Q" * 1000,
            learningObjectives=["O" * 500] * 20,
            allowedVocabulary=["V" * 100] * 60,
            requiredConcepts=["R" * 100] * 40,
            achievedConcepts=["A" * 100] * 40,
            remainingConcepts=["M" * 100] * 40,
        )
        messages = cloud_safe_brain_messages(req, {}, "English")
        serialized = json.dumps(messages, ensure_ascii=False)
        self.assertLessEqual(len(messages[1]["content"]), 1000)
        self.assertLessEqual(len(serialized), 16384)
        self.assertLessEqual(len(messages[0]["content"]), 12000)


if __name__ == "__main__":
    unittest.main()
