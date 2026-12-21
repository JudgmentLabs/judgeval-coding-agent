include "prepare";

# The launch result identifies a new child. A later message can resume the same child.
def target_agent:
  if (.error // "") != "" then null
  elif .toolCall.name == "invoke_subagent" and (.result | type) == "string" then
    (try (.result | capture("\"conversationId\"\\s*:\\s*\"(?<id>[0-9a-fA-F-]{36})\"").id) catch null) // null
  elif .toolCall.name == "send_message" and (.toolCall.args.Recipient | type) == "string"
    and (.toolCall.args.Recipient | test("^[0-9a-fA-F-]{36}$")) then .toolCall.args.Recipient
  else null end;

# The invocation number restarts at zero for each prompt. The step index continues across turns.
(.rootConversationId // .conversationId) as $root_id
| select(($root_id | type) == "string" and $root_id != "" and (.conversationId | type) == "string" and .conversationId != "")
| (.conversationId != $root_id) as $child
| ({
    v: 1,
    harness: "antigravity",
    session_id: $root_id,
    cwd: .cwd,
    model: (.modelName // ""),
    transcript_path: (.transcriptPath // "")
  } + (if $child then {agent_id: .conversationId} else {} end)) as $base
| if .hookEventName == "PreInvocation" or .hookEventName == "PostInvocation" then
    select((.initialNumSteps | type) == "number" and .initialNumSteps >= 0 and .initialNumSteps == (.initialNumSteps | floor))
    | (.initialNumSteps | tostring) as $step
    | if .hookEventName == "PreInvocation" then
        (if .invocationNum == 0 then
           $base + (if $child then {event: "subagent_start", message_id: $step}
                    else {event: "turn_start", turn_id: ("step-" + $step), message_id: $step, prompt: (.lastUserInput // "")} end)
         else empty end),
        ($base + {event: "model_start", message_id: $step})
      else
        $base + {event: "model", message_id: $step}
      end
  elif .hookEventName == "PreToolUse" or .hookEventName == "PostToolUse" then
    select((.toolCall.id | type) == "string" and .toolCall.id != "")
    | $base + {tool_name: .toolCall.name, tool_call_id: .toolCall.id, tool_input: (.toolCall.args // {})}
      + (if .hookEventName == "PreToolUse" then {event: "tool_start"}
         else {event: "tool", is_error: ((.error // "") != ""), bind_agent: target_agent,
               tool_output: (if (.error // "") != "" then .error else (.result // "") end)} end)
  elif .hookEventName == "Stop" then
    $base + {
      event: (if $child then "subagent_end" else "turn_end" end),
      background: (.fullyIdle == false),
      interrupted: (.terminationReason == "USER_CANCELED" or .terminationReason == "ERROR"),
      is_error: (.terminationReason == "ERROR"),
      output: (.error // "")
    }
  else empty end
| judgment_prepare($cfg[0]; $mode; $root; $model)
