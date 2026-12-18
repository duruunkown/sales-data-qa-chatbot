# AI-05: Sales Data Q&A Chatbot

A Streamlit-based natural-language question-and-answering app for querying sales transaction data using **pandas** for deterministic calculations and **Groq** for structured query planning and INR-formatted summaries—without using `eval()` or executing arbitrary code.

## Features
- **Safe Query Planning:** Converts user questions into a structured JSON query plan (`prompts/query_plan_system.txt`) and runs aggregations/filters safely in `pandas`.
- **INR Summaries & Guardrails:** Summarizes results clearly in INR (`prompts/answer_summary_system.txt`) and declines questions outside the dataset instead of guessing.
- **Data Preview & Transparency:** Displays a preview of the loaded dataset (`revenue` computed as `units * unit_price`) and lets users inspect the query plan used for each answer.

## Project Structure
```text
sales-data-qa-chatbot/
├── .streamlit/
│   └── secrets.toml              # Local API key (ignored by Git)
├── data/
│   └── sales_transactions.csv    # Generated 250-row sales dataset
├── prompts/
│   ├── query_plan_system.txt     # System prompt for JSON query planning
│   └── answer_summary_system.txt # System prompt for INR result summaries
├── .env.example                  # Example environment variable template
├── .gitignore                    # Ignored cache, env, and secrets files
├── app.py                        # Main Streamlit application
├── make_data.py                  # Script to generate sales_transactions.csv
├── README.md                     # Project documentation
├── requirements.txt              # Python dependencies
└── test-log.md                   # Test cases and verification log