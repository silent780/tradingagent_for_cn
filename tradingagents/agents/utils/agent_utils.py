from langchain_core.messages import HumanMessage, RemoveMessage

# Import tools from separate utility files
from tradingagents.agents.utils.core_stock_tools import (
    get_stock_data
)
from tradingagents.agents.utils.technical_indicators_tools import (
    get_indicators
)
from tradingagents.agents.utils.fundamental_data_tools import (
    get_fundamentals,
    get_balance_sheet,
    get_cashflow,
    get_income_statement
)
from tradingagents.agents.utils.news_data_tools import (
    get_news,
    get_insider_transactions,
    get_global_news
)


def build_instrument_context(ticker: str) -> str:
    """Describe the exact instrument so agents preserve exchange-qualified tickers."""
    return (
        f"The instrument to analyze is `{ticker}`. "
        "Use this exact ticker in every tool call, report, and recommendation, "
        "preserving any exchange suffix (e.g. `.TO`, `.L`, `.HK`, `.T`)."
    )

def create_msg_delete():
    def delete_messages(state):
        """Clear messages and add placeholder for Anthropic compatibility"""
        messages = state["messages"]

        # Remove all messages
        removal_operations = [RemoveMessage(id=m.id) for m in messages]

        # Add a minimal placeholder message
        placeholder = HumanMessage(content="Continue")

        return {"messages": removal_operations + [placeholder]}

    return delete_messages


def get_language_instruction() -> str:
    """Return a language directive string based on config['output_language'].

    Reads the current runtime config and returns an instruction string to append
    to agent prompts so all LLM outputs are produced in the configured language.
    """
    from tradingagents.dataflows.config import get_config

    config = get_config()
    lang = config.get("output_language", "zh")
    _LANG_NAMES = {
        "zh": "Simplified Chinese (简体中文)",
        "en": "English",
        "zh-tw": "Traditional Chinese (繁體中文)",
        "ja": "Japanese (日本語)",
        "ko": "Korean (한국어)",
    }
    lang_name = _LANG_NAMES.get(lang, lang)
    return (
        f"\n\nIMPORTANT: You MUST write your ENTIRE response in {lang_name}. "
        f"All analysis, reports, recommendations, and outputs must be in {lang_name}. "
        "Do not use any other language."
    )
