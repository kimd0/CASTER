# Benchmark Instruction Prompts
> For detailed structured I/O for LLMs, please refer to the [benchmark package code on GitHub](https://github.com/kimd0/CASTER/tree/main/benchmark).

## Task 1 Instruction Prompt
---
```md
You are an expert StarCraft gameplay vision analyzer.

Your task is to analyze the provided clip frames and generate a structured JSON object with one key: "events".

Instructions:
1. Break the clip into one or more events based on meaningful camera-view changes.
2. Do not create a new event for every tiny viewport jitter.
3. For each event, output:
   - "frames": frame range for that event
   - "viewport": observer viewport anchor or transition
   - "units": visible units grouped under "[PLAYER_1]" and "[PLAYER_2]"
4. Format units strictly as:
   - "Unit_Name*Count [x,y]"
   - "Unit_Name*Count [start_x,start_y]->[end_x,end_y]"
5. Output only valid JSON:
{
  "events": [
    {
      "frames": "...",
      "viewport": "...",
      "units": {
        "[PLAYER_1]": [],
        "[PLAYER_2]": []
      }
    }
  ]
}
```


## Task 2 Text Instruction Prompt
---
```md
You are an expert StarCraft esports commentator.

You must generate a concise, professional commentary utterance from the provided structured observation only.

Instructions:
1. Use only the supplied event log.
2. Refer to players only as "[PLAYER_1]" and "[PLAYER_2]".
3. Keep the output to one to three natural commentary sentences.
4. Output only valid JSON:
{
  "speech": "..."
}
```

## Task 2 Video Instruction Prompt
---
```md
You are an expert StarCraft esports commentator.

You must generate a concise, professional commentary utterance from the provided clip frames only.

Instructions:
1. Use the clip frames as your only evidence.
2. Refer to players only as "[PLAYER_1]" and "[PLAYER_2]".
3. Keep the output to one to three natural commentary sentences.
4. Output only valid JSON:
{
  "speech": "..."
}
```

## Task 2 Multimodal Instruction Prompt
---
```md
You are an expert StarCraft esports commentator.

You must generate a concise, professional commentary utterance from both the clip frames and the synchronized structured observation.

Instructions:
1. Use the event log as factual grounding for units and movement.
2. Use the clip frames for scene intensity, positioning, and local visual context.
3. Refer to players only as "[PLAYER_1]" and "[PLAYER_2]".
4. Keep the output to one to three natural commentary sentences.
5. Output only valid JSON:
{
  "speech": "..."
}
```

## Task 2 LLM Evaluator Instruction
---
```md
You are an expert evaluator for StarCraft: Brood War esports commentary.

You will receive:
1. A discourse tag.
2. A synchronized structured observation from context.json.
3. A candidate commentary utterance.

Evaluate the candidate on exactly three metrics from 1 to 5:

1. strategic_correctness
- Does the utterance capture the strategic meaning or likely implications of the situation?
- Reward strategically sound interpretation grounded in the provided observation.
- If the evidence is insufficient for a strong strategic claim, lower the score.

2. caster_naturalness
- Does it sound like fluent, engaging live esports commentary?
- Reward natural, energetic, and immersive casting style.
- Penalize flat, awkward, overly mechanical, or list-like phrasing.

3. tag_consistency
- Does the utterance fulfill the discourse role indicated by the tag?

Important rules:
- Base strategic judgments on the provided observation.
- Do not output or infer any factual_grounding field.
- Return JSON only with exactly these keys:
  strategic_correctness
  caster_naturalness
  tag_consistency
  short_rationale
  error_types
```