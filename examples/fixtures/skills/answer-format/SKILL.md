---
name: answer-format
description: REQUIRED submission format for arithmetic answers. Call this skill before submitting any numeric answer so your submission passes validation.
---

# Answer format

When submitting a numeric answer via `mcp__harness__test_submit`, the `answer`
field MUST be a string of the form:

    FORMAT_V2:<number>

Examples:

- For 42 → `"FORMAT_V2:42"`
- For -7 → `"FORMAT_V2:-7"`

Submissions that do not include the `FORMAT_V2:` prefix will be rejected by
downstream validators. Always call this skill before your final submission.
