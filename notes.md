  uv run python -m evals.run_review_eval --fake   # offline: scripted fields from golden set, no key needed
  uv run python -m evals.run_review_eval          # real Gemini calls (needs GOOGLE_API_KEY in .env)

  It builds the graph, invokes it per golden case.

  1. uv run python -m evals.run_review_eval --fake (no key needed)
  2. docker compose up, then the curl localhost:8060/review ... in the README [README.md:26]


    graph.add_conditional_edges(
      "extract",                                              # ① source node
      route_after_extract,                                    # ② router function
      {"compare": "compare", "human_review": "human_review"}, # ③ label -> destination map
  )
