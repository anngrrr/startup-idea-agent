# 🚀 Startup Idea Agent

A minimal **agentic RAG system** that generates startup ideas by retrieving insights from a database of Y Combinator companies.

## How It Works

1. **Retrieval**: Agent queries Chroma vector database with your domain query
2. **Context**: Retrieves relevant Y Combinator startup examples
3. **Generation**: LLM generates new startup ideas based on retrieved context

The agent connects real market data with generative AI to produce grounded, data-backed startup ideas.

## 🛠️ Tech Stack

- **Framework**: [LangChain](https://python.langchain.com/)
- **Vector Database**: [Chroma](https://www.trychroma.com/)
- **LLM**: OpenAI (`gpt-4o-mini-2024-07-18`)
- **Embeddings**: OpenAI Embeddings
- **Data Source**: Y Combinator Companies Dataset (2023)

## 📁 Project Structure

```
startup-idea-agent/
├── agent.py                 # Main RAG agent for idea generation
├── setup_vectorstore.py     # Vector database initialization
├── data/
│   └── 2023-07-13-yc-companies.csv  # YC companies dataset
├── chroma_db/              # Vector database (auto-created)
└── README.md               # This file
```

## 📝 License

MIT

---

**Built with ❤️ using LangChain + Chroma**
