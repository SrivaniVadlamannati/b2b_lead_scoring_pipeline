"""
llm_profile.py

Uses LangChain to turn a raw scraped company profile + its top semantic
match into a short, human-readable rationale a sales rep could read in
five seconds ("why this lead, why this service"). This is the RAG-style
piece of the pipeline: the "retrieval" is semantic_match.py's vector
search, and this module is the "generation" step that turns retrieved
context into a grounded summary.

If OPENAI_API_KEY isn't set, `build_rationale()` still returns a
deterministic templated summary (via the same LangChain PromptTemplate)
so the pipeline is fully runnable without an LLM API key -- swap in a
real chat model by setting OPENAI_API_KEY and the same prompt template
will be sent to the model instead.
"""

from langchain_core.prompts import PromptTemplate

import config

RATIONALE_PROMPT = PromptTemplate.from_template(
    """You are a B2B sales analyst. Given a company profile and a matched
service offering, write a 2-sentence rationale explaining why this
company is a good fit for this service.

Company: {company_name}
Industry: {industry}
Description: {description}
Tech stack signals: {tech_stack}

Matched service: {service_name}
Similarity score: {similarity}

Rationale:"""
)


def build_rationale(company: dict, match: dict) -> str:
    prompt_text = RATIONALE_PROMPT.format(
        company_name=company.get("name", "Unknown company"),
        industry=company.get("industry") or "Unknown",
        description=(company.get("description") or "")[:300],
        tech_stack=company.get("tech_stack") or "none detected",
        service_name=match["service_name"],
        similarity=match["similarity"],
    )

    if config.USE_REAL_LLM:
        return _call_openai_chat(prompt_text)

    return _templated_fallback(company, match)


def _call_openai_chat(prompt_text: str) -> str:
    from openai import OpenAI

    client = OpenAI(api_key=config.OPENAI_API_KEY)
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt_text}],
        max_tokens=120,
    )
    return resp.choices[0].message.content.strip()


def _templated_fallback(company: dict, match: dict) -> str:
    industry = company.get("industry") or "its industry"
    return (
        f"{company.get('name', 'This company')} operates in {industry} and shows profile "
        f"signals aligned with \"{match['service_name']}\" "
        f"(similarity {match['similarity']}). Worth a closer look from sales."
    )
