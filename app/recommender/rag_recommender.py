import os
import re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from app.recommender.hybrid_recommender import HybridRecommender


DEFAULT_MODEL = ("HuggingFaceTB/SmolLM2-360M-Instruct")

MODEL_NAME = os.getenv("RAG_MODEL", DEFAULT_MODEL)

COURSE_CODE_PATTERN = re.compile(r"\b[A-Z]{2,5}\s?\d{3}\b")

def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


class RAGRecommender:

    def __init__(self, retriever=None):
        self.retriever = (
            retriever
            if retriever is not None
            else HybridRecommender()
        )

        self.device = get_device()

        print(f"Loading RAG model: {MODEL_NAME}")
        print(f"Generation device: {self.device}")

        self.tokenizer = (AutoTokenizer.from_pretrained( MODEL_NAME))

        self.model = (AutoModelForCausalLM.from_pretrained(MODEL_NAME))

        self.model.to(self.device)
        self.model.eval()

    def _build_context(self, courses):
        blocks = []

        for rank, course in enumerate(
            courses,
            start=1
        ):
            description = course.get(
                "description",
                ""
            )

            if description is None:
                description = ""

            block = (
                f"Rank {rank}\n"
                f"Course code: "
                f"{course['course_code']}\n"
                f"Title: "
                f"{course['title']}\n"
                f"Department: "
                f"{course['department']}\n"
                f"Description: "
                f"{description}"
            )

            blocks.append(block)

        return "\n\n".join(blocks)

    def _generate_course_explanation(
        self,
        query,
        course
    ):
        messages = [
            {
                "role": "system",
                "content": (
                    "You explain why a retrieved university course "
                    "matches a student's interests. "
                    "Use ONLY the supplied course description. "
                    "Write exactly one concise sentence. "
                    "Do not mention or invent any course code, "
                    "course title, professor, prerequisite, schedule, "
                    "difficulty, workload, or degree requirement. "
                    "Do not add an introduction or conclusion."
                )
            },
            {
                "role": "user",
                "content": (
                    f"Student interests:\n"
                    f"{query}\n\n"
                    f"Course description:\n"
                    f"{course['description']}\n\n"
                    "Explain why this course matches the "
                    "student's interests."
                )
            }
        ]

        inputs = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )

        inputs = inputs.to(self.device)

        input_length = (inputs["input_ids"].shape[-1])

        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=80,
                do_sample=False,
                pad_token_id=(self.tokenizer.eos_token_id)
        )

        generated_tokens = outputs[0, input_length:]

        explanation = (
            self.tokenizer.decode(
                generated_tokens,
                skip_special_tokens=True,
            )
            .strip()
        )

        return explanation

    def _check_course_codes(
        self,
        explanation,
        courses
    ):
        expected = {
            course["course_code"].replace(" ", "")
            for course in courses
        }

        mentioned = {
            code.replace(" ", "")
            for code in (
                COURSE_CODE_PATTERN.findall(
                    explanation
                )
            )
        }

        unexpected = sorted(
            mentioned - expected
        )

        missing = sorted(
            expected - mentioned
        )

        passed = (
            len(unexpected) == 0
            and len(missing) == 0
        )

        return {
            "passed": passed,
            "unexpected_course_codes": unexpected,
            "missing_course_codes": missing
        }

    def recommend(
        self,
        query,
        top_k=5
    ):
        courses = (
            self.retriever.recommend(
                query,
                top_k=top_k,
                alpha=0.1,
            )
        )

        recommendations = []

        for course in courses:
            explanation = (self._generate_course_explanation(query, course))

            recommendations.append({
                "course_code":
                    course["course_code"],

                "title":
                    course["title"],

                "department":
                    course["department"],

                "description":
                    course["description"],

                "hybrid_score":
                    course["hybrid_score"],

                "explanation":
                    explanation,
            })

        return {
            "query": query,
            "recommendations":
                recommendations,
        }


def main():
    recommender = RAGRecommender()

    query = input(
        "Enter your interests: "
    )

    result = recommender.recommend(
        query,
        top_k=5
    )

    print("\nRAG Recommendations\n")

    for rank, course in enumerate(
        result["recommendations"],
        start=1
    ):
        print(
            f"{rank}. "
            f"{course['course_code']} - "
            f"{course['title']}"
        )

        print(
            f"   Department: "
            f"{course['department']}"
        )

        print(
            f"   Hybrid score: "
            f"{course['hybrid_score']:.4f}"
        )

        print(
            f"   Why: "
            f"{course['explanation']}"
        )

        print()


if __name__ == "__main__":
    main()