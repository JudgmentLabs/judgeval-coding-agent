# Shared by adapter maps. One jq applies the map and this filter.
# Commands pass through so a session toggle still runs when tracing is off.
#
# An event goes map -> capture policy -> hidden calls -> redact -> inbox. The rules are data: redact-rules.json is
# the source, and scripts/gen_redact.py composes it into redact-compiled.json, which this loads. judgment_core/redact.py
# reads the same source, and its functions mirror the steps below (tests/test_redact.py checks they agree). A project's
# tracing.json adds to or trims the built-in rules (jp_rules): redactPatterns, redactPaths, redactCommands, redactNames,
# redactAllow, redactDisable.
#
# Hidden calls (jp_blank): a tool call that names a file the project's redactPaths matches, or runs a command its
# redactCommands matches, keeps its tool name and loses its arguments and its result, each replaced by [REDACTED:<rule>].
# Nothing else in the turn changes, and nothing is hidden unless the project asks.
#
# Redaction: one blob of every string and key in the event's text fields gives the pairs (found text, replacement, rule):
# env values, then each rule, every one a complete match on the unchanged blob, one pair per found text, longest first.
# Members under secret names (secret_field) are found in the fields' JSON as "key":"value", made exact with the closing quote. Each field
# then gets its members, then the pairs, replaced as literals in its JSON, when every pair can only sit inside a string
# there (no quote; a character no number, true, false, null, or punctuation holds): so a replacement never touches a
# number or the syntax. Otherwise the pairs are replaced in each string value. Every replacement is counted into records
# {rule, field, count}, carried on the event as `redactions`. When two keys of one object would become the same
# placeholder (the field has fewer members after), the field is redone with every replacement numbered (#1, #2, ...), so
# no member is lost. A found text still there afterwards (it spanned two strings of the blob) fails the event closed.
# JSON nested in a string deeper than the rules read is decoded into layers (jp_layers); a find there is replaced as
# encoded where it sits. env_found records which env values the raw text held, before anything can fail.
#
# jq compiles this on every hook run, on the agent's critical path, at about 1.5 microseconds per instruction: so no
# recursive walker, and only C builtins or tiny definitions (no any, first-of-many, test, gsub, to_entries, paths,
# limit). tests/bench_hook.py measures the hook.

import "redact-compiled" as $redact_rules;

def jp_trim: _match_impl("\\S(?:[\\s\\S]*\\S)?"; null; false)[0].string // "";
def jp_ltrim: _match_impl("\\S[\\s\\S]*"; null; false)[0].string // "";
def jp_before($re): _match_impl("^([\\s\\S]*?)" + $re + "$"; null; false)[0].captures[0].string;
def jp_join($x): .[:1] + (.[1:] | map($x + .)) | add // "";
def jp_test($re): _match_impl($re; null; true);
# Any of the literals is in the input. No literals (null) means any text.
def jp_holds($needs): . as $t | $needs == null or ([$needs[] as $n | $t | contains($n) | if . then 1 else empty end] != []);
# Split at each of the literals: the pieces, one per line.
def jp_lines($at): reduce $at[] as $c (.; split($c) | jp_join("\n"));
# Every string and key, in order: the items of the blob rules run over, one per line.
def jp_items: [.. | if type == "string" then . elif type == "object" then keys_unsorted[] else empty end];
def jp_blob: jp_items | jp_join("\n");
# The text as it reads $n JSON string encodings down.
def jp_esc($n): if $n == 0 then . else tojson | .[1:-1] | jp_esc($n - 1) end;
# Each JSON object or array a string holds whole, or from the first { or [ of it or of one of its lines, decoded.
def jp_containers:
  (., (if contains("\n") then split("\n")[] else empty end)) as $piece
  | ("{", "[") as $o
  | ($piece | split($o)) as $parts
  | if ($parts | length) < 2 then empty
    else ($o + ($parts[1:] | jp_join($o))) | try fromjson catch null | if type == "object" or type == "array" then . else empty end end;
# For each depth below the items, every string and key of the JSON nested in the strings above it that hold an escaped
# backslash before a quote (JSON deeper than a quote, or one escaped quote, which the rules read). Deeper than $max fails.
def jp_layers($max):
  def go($d):
    [.[] | if contains("\\\"") then jp_containers | jp_items[] else empty end] as $next
    | if $next == [] then empty elif $d == $max then error("redaction limit") else $next, ($next | go($d + 1)) end;
  go(0);
# How many members the value's objects hold in all.
def jp_size: [.. | objects | length] | add;
# Only the fields in $set.
def jp_pick($set): delpaths([keys_unsorted[] | if $set[.] then empty else [.] end]);
# tool_calls as their ids, and their names when $names: a name is free-form text.
def jp_calls($names):
  if (.tool_calls | type) == "array" then {tool_calls: [.tool_calls[] | objects | {id: (.id // .tool_call_id)} + if $names then {name: (.name // .tool_name)} else {} end]} else {} end;
# [text, counts, n] -> each pair [found, replacement, rule] replaced in order as a literal, counted by rule. With $ord,
# each replacement is numbered #n+1, #n+2, ... in the order made: two redacted keys of one object cannot collide.
# A window's matches, leftmost first, one search per distinct match: a secret repeated thousands of times costs one search,
# not a global match whose offsets jq counts from the start of the string for every copy. After each match, only its copies
# followed by the character that ended it are blanked (to the same length, that character kept): a copy followed by anything
# else may start a longer credential, which a later search then finds whole. A match that ends the window is the last one.
# An empty match (a user regex) falls back to the global match.
def jp_scan($re; $budget):
  if $budget < 0 then error("redaction limit") else
    _match_impl($re; null; false)[0] as $m
    | if $m == null then empty
      elif $m.length == 0 then _match_impl($re; "g"; false)[] | if .length > 0 then . else empty end
      else $m, (($m.offset + $m.length) as $e | .[$e:$e + 1] as $c
                | if $c == "" then empty else split($m.string + $c) | jp_join("\u0001" * $m.length + $c) | jp_scan($re; $budget - 1) end) end
  end;
# Each distinct complete match of rule $p on the unchanged text, as [found, kept group + placeholder, rule], sorted.
# Windows: see limits in redact-rules.json. Each window is matched as it is in the text, so every match is a complete span.
# A match that reaches the end of a window that is not the last is left to the next window, which holds it from its start;
# one that starts before the next window does fails closed.
def jp_found($p; $l):
  . as $t
  | (if $p.whole or length <= $l.window then 1 else ((length - $l.window) / $l.step | ceil) + 1 end) as $k
  | reduce range(0; $k) as $i ([];
      (if $k == 1 then $t else $t[$i * $l.step:$i * $l.step + $l.window] end) as $w
      # A short window: one global match, one regex compile, and few enough matches that their offsets cost little. A long
      # one: the scan, so a secret repeated thousands of times costs one search.
      | (. + [$w | if length <= $l.dense
                   then _match_impl($p.re; "g"; false)[] | if .length > 0 then . else empty end else jp_scan($p.re; $l.pairs) end
              | if $i + 1 == $k or .offset + .length < ($w | length) then
                  [.string, (.offset as $at | .captures[0] | if .name == "p" and .offset == $at then .string else null end) + $p.placeholder, $p.id]
                elif .offset < $l.step then error("redaction limit")
                else empty end]
         | unique)
      | if length > $l.pairs then error("redaction limit") else . end);
# The pairs whose redacted text (the found text after its kept prefix) redactAllow does not name.
def jp_allow($allow): [.[] | if $allow[.[0][((.[1] | length) - ("[REDACTED:" + .[2] + "]" | length)):]] then empty else . end];
# Every rule whose needs and pre the text passes, over the unchanged text: one pair per found text, first in rule order,
# longest first. A whole rule fails when the text holds more than `most` of its first need. A find $allow names is left out
# before one pair is kept per found text: the same text found by a second rule still goes.
def jp_pairs($rules; $l; $allow):
  . as $t
  | [$rules[] | . as $p
     | if ($t | jp_holds($p.needs)) and ($p.pre == null or ($t | jp_test($p.pre))) then
         if $p.most and ($t | split($p.needs[0]) | length) > $p.most + 1 then error("redaction limit") else $t | jp_found($p; $l)[] end
       else empty end]
  | jp_allow($allow) | unique_by(.[0]) | sort_by(-(.[0] | length));
# A project's redactNames name as secretNames spells a name: each part lower, UPPER, or Capitalized, joined by _, -, ., or nothing.
def jp_word: ascii_downcase | split("_") | map("(?:" + . + "|" + ascii_upcase + "|" + (.[:1] | ascii_upcase) + .[1:] + ")") | jp_join("[_.-]?");
# The rules this event runs (redact.ruleset): the built-in rules redactDisable keeps, the name rules over the built-in names
# redactNames keeps (!name drops one) and its own, and the project's redactPatterns, redactPaths, and redactCommands; a
# redactPaths !glob excepts the words it matches from the other globs; secretNames.allow and redactAllow as a set. A
# disabled id or a !name no built-in has, a name that is not parts joined by _, or a rule setting that is not a list of
# strings fails closed, as a regex that does not compile does.
def jp_rules($c; $r):
  # A list setting's nonempty strings. Anything else in a trim (redactAllow, redactDisable) is skipped.
  def setting($k): $c[$k] | if type == "array" then [.[] | strings | if . == "" then empty else . end] else [] end;
  def glob: "(?<![^\\n/:])" + ([explode[] | [.] | implode | $r.sensitive.glob[.] // .] | jp_join("")) + "(?![^\\n])";
  def command: $r.sensitive.command.prefix + "(?:" + . + ")" + $r.sensitive.command.unless;
  if [$r.strict[] as $k | $c[$k]
      | if . == null or (type == "array" and ([.[] | strings] | length) == length) then empty else 1 end] != [] then error("redaction limit") else . end
  | (setting("redactDisable") | map({(.): true}) | add // {}) as $off
  | if [$off | keys_unsorted[] | if $r.ids[.] then empty else 1 end] != [] then error("redaction limit") else . end
  | setting("redactNames") as $entries
  | [$entries[] | if startswith("!") then .[1:] else empty end] as $dropped
  | [$entries[] | if startswith("!") then empty else . end] as $names
  | if ($dropped - $r.names.list) != [] or [$names[] | if jp_test("(?<![\\s\\S])[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)*(?![\\s\\S])") then empty else 1 end] != []
    then error("redaction limit") else . end
  | ($entries == []) as $builtin
  | (if $builtin then $r.names.builtin else $r.names.list - $dropped + $names | map(jp_word) | jp_join("|") end) as $alt
  | setting("redactPaths") as $globs
  | reduce (setting("redactPatterns")[], (setting("redactCommands")[] | command), ($globs[] | ltrimstr("!") | glob)) as $re
      (.; ("" | jp_test($re)) as $valid | .)
  | def named($n): $n | {id, placeholder, re: (.parts[0] + "(?:" + $alt + ")" + .parts[1])} + if $builtin then {needs} else {} end;
    def kept: [.[] | if $off[.id] then empty else . end];
    {patterns: (($r.patterns + [named($r.names.assignment)] | kept)
                + [setting("redactPatterns")[] | {id: "custom", re: ., placeholder: "[REDACTED:custom]"}]),
     members: ([named($r.names.field)] | kept),
     structured: ([named($r.names.structured)] | kept),
     paths: [$globs[] | if startswith("!") then empty else {id: "custom_path", re: glob} end],
     unless: [$globs[] | if startswith("!") then .[1:] | glob else empty end],
     commands: [setting("redactCommands")[] | {id: "custom_command", re: command}],
     allow: ($r.allow + setting("redactAllow") | map({(.): true}) | add // {})};
# The rule one tool call is blanked under (redact.call_rule): the first redactCommands command, then redactPaths file,
# its arguments name, or null. The input is the arguments, $name the tool. Arguments already blanked give the rule that blanked them.
# Path rules see one token per line: the tokens of every path and command value, and of a patch only what follows
# sensitive.patch on the lines that name a file. Command rules see each command value on its own.
def jp_call($name; $x; $r):
  $r.sensitive as $s
  | if type == "string" and $s.blanked[.] then $s.blanked[.] else
      ($s.keys + ($s.tools[($name | strings | ascii_downcase) // ""] // {})) as $keys
      # [kind, value]: the kind of the key the string sits under. A string is JSON when it parses (as something other
      # than null or false), else a command. One walk.
      | [(fromjson? // .) | ((strings | {command: .}) // .)
         | .. | objects | . as $o | keys_unsorted[] | $keys[.] as $kind | if $kind then $o[.] | .. | strings | [$kind, .] else empty end] as $kv
      # Split, not a global match: jq counts each match's offset from the start of the string, so many matches cost its square.
      | ([$kv[] | if .[0] == "patch" then ("\n" + .[1]) as $t | $s.patch[] as $p | $t | split("\n" + $p) | .[1:][] | split("\n")[0] // "" else .[1] end]
         | jp_join("\n") | jp_lines($s.split)
         # Without the words a redactPaths !glob matches.
         | if $x.unless == [] then . else split("\n") | [.[] | . as $w | if [$x.unless[] as $u | $w | jp_test($u) | if . then 1 else empty end] != [] then empty else . end] | jp_join("\n") end) as $words
      | first(
          # Each command is its own command line: a quote one leaves open never hides the next one's command.
          ($x.commands[] | . as $p | if [$kv[] | if .[0] == "command" then .[1] else empty end | if jp_holds($p.needs) and jp_test($p.re) then 1 else empty end] != []
             then $p.id else empty end),
          ($x.paths[] | . as $p | if ($words | jp_holds($p.needs)) and ($words | jp_test($p.re)) then $p.id else empty end),
          null)
    end;
# [event, records]: the event with each tool call the project hides blanked (redact.blank_calls for one event), and what
# that replaced. An event passes through untouched unless the project sets redactPaths or redactCommands. The call's own event (tool_input, tool_output), a model's tool_calls, and the tool_results with a blanked
# call's id. A value that is already the placeholder is not counted.
def jp_blank($x; $r):
  def ph: "[REDACTED:" + . + "]";
  def hit($hits): if type == "string" then $hits[.] else null end;
  if $x.paths == [] and $x.commands == [] then [., []] else
  . as $e
  | (if .tool_input != null then .tool_input | jp_call($e.tool_name; $x; $r) else null end) as $own
  | (if (.tool_calls | type) == "array" then .tool_calls else [] end) as $calls
  | (if (.tool_results | type) == "array" then .tool_results else [] end) as $results
  | [$calls[] | if type == "object" then . as $c | (.name // .tool_name) as $n
       | first((("arguments", "input", "tool_input") as $k | $c[$k] | values | jp_call($n; $x; $r) | values), null) else null end] as $rules
  | if $own == null and [$rules[] | values] == [] then [., []] else
      # call id -> rule, the first call with an id winning.
      ([(range(0; $calls | length) as $i | $rules[$i] | values | . as $rule | $calls[$i] | (.id // .tool_call_id) | if type == "string" and . != "" then {(.): $rule} else empty end),
        (if $own and ($e.tool_call_id | type) == "string" and $e.tool_call_id != "" then {($e.tool_call_id): $own} else empty end)]
       | reverse | add // {}) as $hits
      | (($e.tool_call_id | hit($hits)) // $own) as $mine
      | [., []]
      | if $mine and $e.tool_input != null and $e.tool_input != ($mine | ph) then [(.[0] | .tool_input = ($mine | ph)), .[1] + [["tool_input", $mine]]] else . end
      | if $mine and ($e.tool_output // "") != "" and $e.tool_output != ($mine | ph) then [(.[0] | .tool_output = ($mine | ph)), .[1] + [["tool_output", $mine]]] else . end
      | reduce range(0; $calls | length) as $i (.;
          $calls[$i] as $c
          | (if ($c | type) == "object" then (($c.id // $c.tool_call_id) | hit($hits)) // $rules[$i] else null end) as $rule
          | if $rule then reduce ("arguments", "input", "tool_input") as $k (.;
              if $c[$k] != null and $c[$k] != ($rule | ph) then [(.[0] | .tool_calls[$i][$k] = ($rule | ph)), .[1] + [["tool_calls", $rule]]] else . end)
            else . end)
      | reduce range(0; $results | length) as $i (.;
          $results[$i] as $c
          | (if ($c | type) == "object" then ($c.id // $c.tool_call_id) | hit($hits) else null end) as $rule
          | if $rule and $c.response != null and $c.response != ($rule | ph) then [(.[0] | .tool_results[$i].response = ($rule | ph)), .[1] + [["tool_results", $rule]]] else . end)
      | [.[0], (.[1] | group_by(.) | map({rule: .[0][1], field: .[0][0], count: length}))]
    end end;
# [value, placeholder, rule] for each secret-named env value (and each line of one that spans lines) the text holds.
def jp_env($text; $r):
  [$ENV | keys_unsorted[] as $k | $ENV[$k] | (., (if contains("\n") then split("\n")[] | rtrimstr("\r") else empty end))
   | if length >= $r.env.min_length and (. as $v | $text | contains($v)) and jp_test("\\S") then [., $k] else empty end]
  | ([.[][1]] | unique | jp_join("\n") | [_match_impl($r.env.name_re; "g"; false)[] | {(.string): true}] | add) as $secret
  | [.[] | if $secret[.[1]] then [.[0], "[REDACTED:env:" + .[1] + "]", "env:" + .[1]] else empty end]
  | unique | sort_by(-(.[0] | length), .[1]);
# {name, field} for each secret env value a redacted field's text holds, whatever rule then replaces it and whether or
# not the rules fail: the sender reads it to know which env values the hook's text depended on (flush.carry_records).
def jp_env_found($r):
  . as $e
  | [keys_unsorted[] | if $r.fields.plain[.] then empty else . end | . as $k
     | jp_env($e[$k] | jp_blob; $r)[] | {name: .[2][4:], field: $k}]
  | unique | sort_by(.field, .name);
def jp_capture_env:
  $redact_rules::redact_rules[0] as $r
  | [$ENV | keys_unsorted[] as $k | $ENV[$k]
     | (., (if contains("\n") then split("\n")[] | rtrimstr("\r") else empty end))
     | if length >= $r.env.min_length and jp_test("\\S") then [$k, .] else empty end] as $all
  | ([$all[][0]] | unique | jp_join("\n")
     | [_match_impl($r.env.name_re; "g"; false)[] | {(.string): true}] | add // {}) as $eligible
  | ([$all[] | if $eligible[.[0]] then . else empty end] | unique) as $pairs
  | ([$pairs[][0]] | unique) as $names
  | if ($names | length) > $r.limits.pairs or ($names | tojson | utf8bytelength) > 4096 then
      "JUDGMENT_ENV []", "JUDGMENT_NAMES {\"error\":true}"
    else "JUDGMENT_ENV " + ($pairs | tojson), "JUDGMENT_NAMES " + ({names: $names} | tojson) end;
# Every field the class table does not keep plain, redacted, with its records.
def jp_scrub($x; $r; finish):
  delpaths([keys_unsorted[] | if $r.fields.plain[.] then [.] else empty end]) as $sub
  | ([$sub[]] | tojson) as $canonical
  | if [$x.structured[] as $p | if ($canonical | jp_holds($p.needs) and jp_test($p.re)) then 1 else empty end] != [] then
      {structured: true, event: ., sub: $sub, policy: $x, rules: $r, budget: $r.limits.pairs} | finish
    else ($sub | jp_items) as $items
  | ($items | jp_join("\n")) as $text
  # The blob's pairs (layer 0), then each layer of JSON nested in its strings: a find there is encoded as deep as its layer,
  # so it is replaced where it sits. One whose encoding is not in the blob (its JSON was written another way) fails closed.
  | ([$items, ($items | jp_layers($r.limits.depth))] as $layers
     | [range(0; $layers | length) as $i | ($layers[$i] | jp_join("\n")) as $lt
        | ((jp_env($lt; $r) | jp_allow($x.allow)) + ($lt | jp_pairs($x.patterns; ($r.limits + {pairs: $r.limits.sender_pairs}); $x.allow)))[]
        | [(.[0] | jp_esc($i)), (.[1] | jp_esc($i)), .[2]]
        | .[0] as $f | if $text | contains($f) then . else error("redaction limit") end]
     | unique_by(.[0]) | sort_by(-(.[0] | length))) as $pairs
  # A member's text "key":"value is made exact with its closing quote: it is replaced only where it is that whole member.
  | ($canonical | [jp_pairs($x.members; ($r.limits + {pairs: $r.limits.sender_pairs}); $x.allow)[] | [.[0] + "\"", .[1] + "\"", .[2]]]) as $members
  | if $pairs == [] and $members == [] then .
    elif ($pairs | length) == 1 and $members == [] and $r.limits.pairs > 0
         and $pairs[0][1] == ("[REDACTED:" + $pairs[0][2] + "]")
         and ($pairs[0][0] | .[:1] != .[-1:] and (.[1:] | contains($pairs[0][0][:2]) | not))
         and all($sub[]; if type == "string" then . as $s | (tojson | .[1:-1]) == $s else false end) then
      $pairs[0] as $p
      | reduce ($sub | keys_unsorted[]) as $k ([., []];
          ($sub[$k] | split($p[0])) as $parts
          | [(.[0] | setpath([$k]; $parts | jp_join($p[1]))),
             .[1] + (if ($parts | length) > 1 then [{rule: $p[2], field: $k, count: (($parts | length) - 1)}] else [] end)])
      | .[0] as $out | .[1] as $recs
      | if ($out | jp_pick($sub) | jp_blob | contains($p[0])) then error("redaction limit") else . end
      | $out + (if $recs == [] then {} else {redactions: ($recs | sort_by(.field, .rule))} end)
    else {event: ., sub: $sub, pairs: $pairs, members: $members, budget: $r.limits.pairs} | finish end end;
# The sanitized event with its records. When a rule fails (an invalid user regex, a limit), only what is never redacted,
# without labels or tool names: never the raw text.
def jp_redact($c; $capture; finish):
  $redact_rules::redact_rules[0] as $r
  # Recorded before anything can fail, so a failure that drops the text still says which env values it held.
  | jp_env_found($r) as $found
  | delpaths([["env_found"]]) + (if $found == [] then {} else {env_found: $found} end)
  | . as $raw
  # Metadata capture drops the text: only the strip fields and the tool calls' ids and names stay. Otherwise a tool call
  # the project hides is blanked, and what that replaced joins the records the scrub makes (in redact-replace.jq for a frame).
  | try (jp_rules($c; $r) as $x
         | (if $capture == "metadata" then [jp_pick($r.fields.strip) + jp_calls(true) + {prompt: "", output: ""}, []] else jp_blank($x; $r) end) as $b
         | $b[0] | jp_scrub($x; $r; finish)
         | if type == "array" then .[0].error = ($raw | jp_pick($r.fields.bare) + jp_calls(false) + {redaction_error: true}) | .[0].blanked = $b[1]
           elif $b[1] == [] then .
           else .redactions = ($b[1] + (.redactions // []) | sort_by(.field, .rule)) end)
    catch ($raw | jp_pick($r.fields.bare) + jp_calls(false) + {redaction_error: true});

def jp_capture_mode($cfg):
  (if ($cfg | type) == "object" then $cfg else {} end) as $c
  | {metadata: "metadata", full: "full", sanitized: "sanitized"}[$c.capture | strings] // if $c.redact == false then "full" else "sanitized" end;

def jp_prepare($cfg; $mode; $root; $model; finish):
  if .kind == "command" then
    .
  else
    # An empty or cut-off opt-in file is no opt-in. It must never fall back to full capture.
    (if ($cfg | type) == "object" then $cfg else {enabled: false} end) as $c
    | if $c.enabled == false or ({on: "on", off: "off"}[$mode] // {off: "off"}[$c.sessionDefault | strings] // "on") != "on" or (.session_id // "") == "" then
        empty
      else
        # The capture table. judgment_core/optin.py resolve_capture is the same table.
        jp_capture_mode($c) as $capture
        | if $capture == "full" then . else jp_redact($c; $capture; finish) end
        | . as $prepared | (if type == "array" then .[0].event else . end) as $event
        | {capture: $capture, ts: ($event.ts | numbers // (now * 1000 | floor)),
           environment: (($c.environment | strings | if jp_test("\\S") then . else null end) // "production"), project_root: $root} as $stamp
        | if ($prepared | type) == "array" then $prepared | .[0].stamp = $stamp | .[0].default_model = $model
          else $prepared + $stamp
            | if (.model // "") == "" and $model != "" then . + {model: $model} else . end end
      end
  end;

# A frame {event, policy, rules} scrubbed again: the structured pass (redact-structured.jq) masks typed members, then
# sends the rest back through here.
def jp_rescrub(finish): . as $a | $a.event | jp_scrub($a.policy; $a.rules; finish);

# What the hook runs. Replacing finds is deferred: an event with any comes out as a one-element array, a frame the
# hook hands to a second jq (redact-replace.jq, and redact-structured.jq for typed members), so an event with nothing
# to replace never pays to compile that code. jq 1.8 aborts on modules that import function modules, so every module
# here is flat and the program that needs two of them includes both.

def judgment_redact($c; $capture): jp_redact($c; $capture; [.]);
# A label the hook stamps on every event (customer_user_id), as it may be stored: redacted by the project's rules under
# every capture, so its raw value never reaches the disk. A frame when it has finds to replace; a redaction_error event,
# without the label, when a rule fails.
def judgment_label($cfg; $name; $value):
  {($name): $value} | jp_redact(if ($cfg | type) == "object" then $cfg else {} end; "sanitized"; [.]);
def judgment_prepare($cfg; $mode; $root; $model):
  .bind_task as $task
  | (if .harness == "cursor" and .event == "turn_start" then (.prompt | strings | jp_trim) // "" else "" end) as $prompt
  | del(.bind_task, .prompt_key)
  | jp_prepare($cfg; $mode; $root; $model; [.])
  | jp_capture_env,
    (if ($task | type) == "string" and $task != "" then "JUDGMENT_BIND " + ($task | tojson) else empty end),
    (if $prompt != "" then "JUDGMENT_PROMPT " + ($prompt | tojson) else empty end), .;
