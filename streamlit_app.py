import json
import streamlit as st
from agent import MathAgent

st.set_page_config(page_title="Agentic Math", page_icon="🧮", layout="centered")
st.title("🧮 Agentic Math")
st.caption("Expression solving with correct precedence and unary signs. Tools are LLM-callable for agentic use.")

agent = MathAgent()

tab1, tab2 = st.tabs(["Expression Solver", "Tool Schemas"])

with tab1:
    st.subheader("Expression Solver")
    expr = st.text_input("Expression", value="8 + 4 - 3 / 2 * 5")
    if st.button("Solve Expression"):
        try:
            plan, result = agent.route(expr)
            st.success(f"Result: {result}")
            with st.expander("Plan / Trace"):
                for step in plan:
                    st.write("•", step)
        except Exception as e:
            st.error(str(e))

with tab2:
    st.subheader("LLM-Callable Tool Schemas")
    st.code(json.dumps(agent.tool_schemas(), indent=2), language="json")

st.markdown("---")
st.markdown(
    "**Tips:**\n"
    "- Expression: supports `+ - * / % ^ ( )` and unary `+/-`, e.g., `-3^2 + 5`\n"
    "- Each math function (add, subtract, multiply, etc.) acts as an agentic tool callable by an LLM."
)
