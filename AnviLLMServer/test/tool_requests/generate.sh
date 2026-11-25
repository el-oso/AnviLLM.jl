#!/bin/bash
# Regenerates cases.json: what llama-server answers (status and error message, for a model that
# loads in a moment on the CPU) to chat requests whose tool fields are malformed or unusual.
#
#   generate.sh PORT   (a llama-server --jinja is listening on PORT)
#
# Each case is a JSON fragment merged into a one-message request; `status` 200 means the request
# was accepted (the error message is then empty).
port=$1
here=$(cd "$(dirname "$0")" && pwd)
cases=(
  '{"tool_choice":"bogus"}'
  '{"tool_choice":"required"}'
  '{"tool_choice":"none"}'
  '{"tool_choice":"auto"}'
  '{"tool_choice":null}'
  '{"tool_choice":5}'
  '{"tool_choice":true}'
  '{"tool_choice":{"type":"function","function":{"name":"get_weather"}}}'
  '{"tool_choice":"Required"}'
  '{"tool_choice":""}'
  '{"parallel_tool_calls":"yes"}'
  '{"parallel_tool_calls":false}'
  '{"tools":[]}'
  '{"tools":null}'
  '{"tools":[{"type":"function"}]}'
  '{"tools":[{"type":"function","function":{"description":"x"}}]}'
  '{"tools":{"a":1}}'
  '{"tools":"x"}'
  '{"tools":5}'
  '{"tools":[{"type":"foo","function":{"name":"a"}}]}'
  '{"tools":[{"type":5,"function":{"name":"a"}}]}'
  '{"tools":[{"function":{"name":"a"}}]}'
  '{"tools":["x"]}'
  '{"tools":[null]}'
  '{"tools":[[1,2]]}'
  '{"tools":[{"type":"function","function":"str"}]}'
  '{"tools":[{"type":"function","function":[1]}]}'
  '{"tools":[{"type":"function","function":null}]}'
  '{"tools":[{"type":"function","function":{"name":7}}]}'
  '{"tools":[{"type":"function","function":{"name":null}}]}'
  '{"tools":[{"type":"function","function":{"name":"a","description":5}}]}'
  '{"tools":[{"type":"function","function":{"name":"a","defer_loading":3}}]}'
  '{"tools":[{"type":"function","defer_loading":"yes","function":{"name":"a"}}]}'
  '{"tools":[{"type":"function","function":{"name":5,"x":1.50,"y":[1,"a/b\n\u0001","é\"\\"],"z":1e20,"w":-0.0,"v":12345678901234567890,"u":[],"t":{},"s":null,"r":true,"q":0.1,"p":1e-7,"o":3.0,"n":123456789012345.0,"m":1.5e300,"l":0.00001234}}]}'
  '{"tools":[{"type":"function","function":{"name":"a","parameters":{"type":"object","properties":{"x":{"type":"string"}}}}}],"grammar":"root ::= \"a\""}'
  '{"tools":[{"type":"function","function":{"name":"a"}}],"tool_choice":"none","grammar":"root ::= \"a\""}'
  '{"tools":[{"type":"function","function":{"name":"a"}}],"tool_choice":"bogus"}'
)
{
  echo "["
  sep=""
  for c in "${cases[@]}"; do
    body=$(jq -c '. + {messages:[{role:"user",content:"hi"}], max_tokens:1, temperature:0}' <<<"$c")
    out=$(curl -s -m 600 -w '\n%{http_code}' localhost:$port/v1/chat/completions -H 'Content-Type: application/json' -d "$body")
    status=${out##*$'\n'}
    resp=${out%$'\n'*}
    message=$(jq -r '.error.message // ""' <<<"$resp")
    jq -n --argjson fragment "$c" --argjson status "$status" --arg message "$message" '{fragment:$fragment,status:$status,message:$message}' | sed 's/^/  /' | sed '$!s/$//' | sed "1s/^/$sep/" 
    sep=","
  done
  echo "]"
} > "$here/cases.json"
