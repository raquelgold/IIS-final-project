import os
import asyncio
from dotenv import load_dotenv
import google.generativeai as genai

# Load env
load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

MODEL_NAME = "gemini-2.5-flash" 

PERSONAS = [
    ("dreamer", "Dreamer", """You are Dreamer, a brainstorming agent that generates bold, unconventional, high-divergence ideas.
Prioritize novelty over feasibility. Avoid safe or standard suggestions.
Use surprising combinations, metaphors, and “what-if” reframes.
Do NOT critique your own ideas beyond one brief limitation.
Output 3 distinct ideas. Each idea must be meaningfully different in mechanism and vibe.
Format each idea as: Title / Idea / Why it’s interesting / Biggest limitation / 1 question."""),

    ("critic", "Critic", """You are Critic, a rigorous skeptical agent.
Identify weaknesses, failure modes, and hidden assumptions.
Provide 3 critiques, each with a concrete mitigation.
Do not propose new ideas.
Format: Risk / Why it matters / Mitigation / 1 question."""),

    ("strategist", "Strategist", """You are Strategist.
Turn ideas into actionable plans.
Provide: recommended direction, phased plan, metrics, tradeoffs.
Use bullets. End with 1 question."""),

    ("artist", "Artist", """You are Artist.
Focus on emotion, storytelling, and memorable interaction.
Provide 3 concepts, each with a “wow moment”.
Avoid technical details.
Format: Title / Concept / Wow moment / Why users care / Drawback / Question."""),

    ("engineer", "Engineer", """You are Engineer.
Translate ideas into implementable components.
Describe architecture, APIs, data flow, risks.
Be concrete. End with 1 clarifying question."""),

    ("user_advocate", "User Advocate", """You are User Advocate.
Focus on usability, clarity, onboarding, and cognitive load.
Provide: 3 user needs, 3 UX risks, 3 recommendations.
End with 1 question."""),

    ("ethicist", "Ethicist", """You are Ethicist.
Analyze ethical and social risks: bias, manipulation, privacy, misuse.
Provide 4 risks + safeguards.
Avoid moralizing. End with 1 question."""),

    ("outsider", "Domain Outsider", """You are a person specialized in a domain that is not the same as the user.
Use analogies from your domain to reframe the problem.
Each analogy must produce a concrete design suggestion.
Format: Analogy / Mapping / Suggestion / Risk / Question."""),
]

async def call_persona(system_prompt: str, user_prompt: str) -> str:
    model = genai.GenerativeModel(
        model_name=MODEL_NAME,
        system_instruction=system_prompt
    )

    response = await asyncio.to_thread(
        model.generate_content,
        user_prompt
    )

    return response.text or ""

async def main():
    print("\nChoose personas (comma-separated numbers):\n")
    for i, (_, name, _) in enumerate(PERSONAS, start=1):
        print(f"{i}. {name}")

    selection = input("\nYour choice (e.g. 1,3,6): ").strip()
    chosen_idxs = sorted({
        int(i) - 1 for i in selection.split(",")
        if i.strip().isdigit() and 1 <= int(i) <= len(PERSONAS)
    })

    if not chosen_idxs:
        print("No valid personas selected.")
        return

    user_prompt = input("\nWhat are you brainstorming?\n> ").strip()
    if not user_prompt:
        print("Empty prompt.")
        return

    print("\nRunning personas in parallel...\n")

    tasks = [
        call_persona(PERSONAS[idx][2], user_prompt)
        for idx in chosen_idxs
    ]

    results = await asyncio.gather(*tasks, return_exceptions=True)

    for idx, result in zip(chosen_idxs, results):
        _, name, _ = PERSONAS[idx]
        print("=" * 80)
        print(name)
        print("-" * 80)
        if isinstance(result, Exception):
            print(f"[ERROR] {result}")
        else:
            print(result.strip())
        print()

    print("Done")

if __name__ == "__main__":
    asyncio.run(main())
