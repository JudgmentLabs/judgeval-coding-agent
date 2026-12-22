include "prepare";

def is_uuid:
  type == "string" and test("^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$");

# CLI 1.6.1 puts the launch record between a header and a note. Parse only the record under that header.
def launch_record:
  if type != "string" then .
  else
    (if startswith("Created the following subagent:") or startswith("Created the following subagents:") then
       (capture("\\ACreated the following subagents?:\\s*(?<record>\\{.*\\}|\\[.*\\])"; "m").record // "")
     else . end)
    | try fromjson catch null
  end;

# The launch result identifies new children. A later message can resume a child.
def target_agents:
  if (.error // "") != "" then []
  elif .toolCall.name == "invoke_subagent" then
    (.result | launch_record) as $r
    | if ($r | type) == "object" then
        if ($r.conversationId | is_uuid) then [$r.conversationId]
        elif ($r.conversationIds | type) == "array" then [$r.conversationIds[] | select(is_uuid)]
        elif (($r.subagents // $r.Subagents // $r.results) | type) == "array" then
          [($r.subagents // $r.Subagents // $r.results)[] | objects | .conversationId | select(is_uuid)]
        else [] end
      elif ($r | type) == "array" then
        [$r[] | (if type == "string" then . elif type == "object" then .conversationId else empty end) | select(is_uuid)]
      else [] end
  elif .toolCall.name == "send_message" and (.toolCall.args.Recipient | is_uuid) then
    [.toolCall.args.Recipient]
  else [] end;

def target_agent:
  target_agents | if length == 0 then null elif length == 1 then .[0] else . end;

# The invocation number restarts at zero for each prompt. The step index continues across turns.
jp_capture_mode($cfg[0]) as $capture
| (.rootConversationId // .conversationId) as $root_id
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
      + (if (.stepIdx | type) == "number" and .stepIdx >= 0 and .stepIdx == (.stepIdx | floor)
         then {message_id: (.stepIdx | tostring)} else {} end)
      + (if .hookEventName == "PreToolUse" then {event: "tool_start"}
         else {event: "tool", is_error: ((.error // "") != ""), bind_agent: target_agent,
               tool_output: (
                 # The sender must verify the launch before it can restore a task log from the transcript.
                 if .toolCall.name == "manage_task" and $capture != "full" then
                   if (.result // "") == "" and (.error // "") == "" then "" else "[REDACTED:task_output]" end
                 elif (.error // "") != "" then .error
                 else (.result // "") end
               )} end)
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
