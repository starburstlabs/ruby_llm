# frozen_string_literal: true

require 'spec_helper'
require_relative '../../../support/search_tool_helpers'

RSpec.describe RubyLLM::Protocols::Responses::Chat do
  include_context 'with a search tool'

  let(:protocol) { RubyLLM::Protocols::Responses.allocate }
  let(:tools) { { tool_search: search_tool, lookup_order: RubyLLM::Tool::Deferred.new(target) } }
  let(:model) { RubyLLM.models.find(model_for(:openai), provider: :openai) }
  let(:declaration) do
    { type: 'tool_search', execution: 'client', description: 'Finds tools for a task',
      parameters: search_tool.parameters_schema }
  end

  def render(messages = [], registered: tools, **options)
    protocol.send(:render_payload, messages, tools: registered, model:, temperature: nil, **options)
  end

  def request(messages = [], registered: tools, **options)
    protocol.send(:apply_tool_search, render(messages, registered:, **options), registered)
  end

  def parse(output)
    protocol.send(:parse_completion_body, responses_body(output), raw: nil)
  end

  def stream(*events)
    accumulator = RubyLLM::Protocol::StreamAccumulator.new
    events.each { |event| accumulator.add(protocol.send(:build_chunk, event)) }
    accumulator.to_message(nil)
  end

  def item_event(step, item)
    { 'type' => "response.output_item.#{step}", 'output_index' => 0, 'item' => item }
  end

  def started_search_item = client_search_item(arguments: {}).merge('status' => 'in_progress')

  def native_history(result = RubyLLM::ToolSearchResults.new(:lookup_order))
    [pending_search_message(raw: [client_search_item]), search_result_message(result)]
  end

  def types(items)
    items.map { |item| item[:type] || item['type'] }
  end

  def reasoning_item
    { 'type' => 'reasoning', 'id' => 'rs_1', 'summary' => [], 'encrypted_content' => 'sealed' }
  end

  def raw_function_call(name: 'tool_search', call_id: 'search_1', arguments: '{"query":"orders"}', **item)
    { 'type' => 'function_call', 'id' => "fc_#{call_id}", 'call_id' => call_id, 'name' => name,
      'arguments' => arguments, 'status' => 'completed', **item }
  end

  it 'declares a nameless client search beside the deferred definitions, without the hosted search' do
    payload = request

    expect(payload[:tools]).to eq([declaration, lookup_definition])
    expect(protocol.send(:apply_tool_search, payload, tools)).to eq(payload)
  end

  it 'declares an ordinary function without a deferred tool' do
    declared = render(registered: { tool_search: search_tool, lookup_order: target })[:tools]

    expect(declared.map { |tool| tool.slice(:type, :name) })
      .to eq([{ type: 'function', name: 'tool_search' }, { type: 'function', name: 'lookup_order' }])
  end

  it 'merges the provider options of the search tool into its declaration' do
    FindTools.provider_options(parameters: { 'properties' => { 'query' => { 'description' => 'A few words' } } })

    expect(request[:tools].first).to eq(
      declaration.merge(parameters: search_tool.parameters_schema.merge(
        'properties' => { 'query' => { 'type' => 'string', 'description' => 'A few words' } }
      ))
    )
  end

  it 'renders a search call and its result as client items without raw content' do
    payload = render([pending_search_message, search_result_message])

    expect(payload[:input]).to eq([search_call_item, search_output])
  end

  it 'replays a raw ordinary call to the search tool as a client search, as it renders without raw content' do
    replayed = render([pending_search_message(raw: [reasoning_item, raw_function_call]), search_result_message])
    synthesized = render([pending_search_message, search_result_message])

    expect(replayed[:input]).to eq([reasoning_item, search_call_item, search_output])
    expect(replayed[:input].drop(1)).to eq(synthesized[:input])
  end

  it 'leaves the raw call to an ordinary tool in the same turn as it was' do
    order_call = raw_function_call(name: 'lookup_order', call_id: 'order_1', arguments: '{"order_id":"42"}')
    calls = [RubyLLM::ToolCall.new(id: 'search_1', name: 'tool_search', arguments: { 'query' => 'orders' }),
             RubyLLM::ToolCall.new(id: 'order_1', name: 'lookup_order', arguments: { 'order_id' => '42' })]
    message = RubyLLM::Message.new(role: :assistant, content: nil, tool_calls: calls.to_h { |call| [call.id, call] },
                                   raw_content: [reasoning_item, raw_function_call, order_call])
    result = RubyLLM::Message.new(role: :tool, content: 'Order 42 shipped', tool_call_id: 'order_1')

    expect(render([message, search_result_message, result])[:input])
      .to eq([reasoning_item, search_call_item, order_call, search_output,
              { type: 'function_call_output', call_id: 'order_1', output: 'Order 42 shipped' }])
  end

  it 'replays raw content that is no list of output items as it is' do
    raw = { 'response' => { 'id' => 'int_1', 'steps' => [] } }
    message = RubyLLM::Message.new(role: :assistant, content: 'Done', raw_content: raw)

    expect(render([message])[:input]).to eq([raw])
  end

  it 'answers a search replayed from the provider with the definitions it loaded' do
    payload = render(native_history)

    expect(types(payload[:input])).to eq(%w[tool_search_call tool_search_output])
    expect(payload[:input].last).to eq(search_output)
  end

  it 'keeps client search and ordinary calls distinct in the same provider output' do
    order_call = raw_function_call(name: 'lookup_order', call_id: 'order_1', arguments: '{"order_id":"42"}')
    message = parse([client_search_item, order_call])
    result = RubyLLM::Message.new(role: :tool, content: 'Order 42 shipped', tool_call_id: 'order_1')

    expect(message.tool_calls.values).to contain_exactly(
      have_attributes(name: 'tool_search', provider_call_id: 'search_1', arguments: { 'query' => 'orders' }),
      have_attributes(name: 'lookup_order', provider_call_id: 'order_1', arguments: { 'order_id' => '42' })
    )
    expect(render([message, search_result_message, result])[:input])
      .to eq([client_search_item, order_call, search_output,
              { type: 'function_call_output', call_id: 'order_1', output: 'Order 42 shipped' }])
  end

  it 'leaves a hosted search call in the server history' do
    message = parse([client_search_item.merge('execution' => 'server', 'call_id' => nil)])

    expect(message.tool_calls).to be_empty
    expect(message.server_tool_calls.map(&:type)).to eq(['tool_search_call'])
  end

  it 'parses a client search as a call named tool_search, and keeps the provider item for replay' do
    message = parse([client_search_item])

    expect(message.tool_calls['search_1']).to have_attributes(name: 'tool_search', namespace: nil,
                                                              arguments: { 'query' => 'orders' })
    expect(message.server_tool_calls).to eq([])
    expect(message.raw_content).to eq([client_search_item])
    expect(types(render([message.without_native_content, search_result_message])[:input]))
      .to eq(%w[tool_search_call tool_search_output])
  end

  it 'parses malformed search arguments as an empty call' do
    call = parse([client_search_item(arguments: 'not json')]).tool_calls['search_1']
    message = RubyLLM::Message.new(role: :assistant, content: nil, tool_calls: { 'search_1' => call })

    expect(call.arguments).to eq({})
    expect(call).to be_malformed_arguments
    expect(render([message])[:input].first).to include(type: 'tool_search_call', arguments: {})
  end

  it 'replays the provider item of a malformed search with an empty object, and a function call with empty text' do
    order_call = raw_function_call(name: 'lookup_order', call_id: 'order_1', arguments: 'not json')
    sound_call = raw_function_call(name: 'lookup_order', call_id: 'order_2', arguments: '{"order_id":"7"}')
    message = parse([reasoning_item, client_search_item(arguments: 'not json'), order_call, sound_call])
    result = RubyLLM::Message.new(role: :tool, content: 'Order 42 shipped', tool_call_id: 'order_1')

    expect(render([message, search_result_message, result])[:input].first(4))
      .to eq([reasoning_item, client_search_item.merge('arguments' => {}), order_call.merge('arguments' => '{}'),
              sound_call])
  end

  it 'replays raw content that is no list of output items as it is beside a malformed call' do
    raw = { 'response' => { 'id' => 'int_1', 'steps' => [] } }
    call = RubyLLM::ToolCall.new(id: 'order_1', name: 'lookup_order', malformed_arguments: 'not json')
    message = RubyLLM::Message.new(role: :assistant, content: nil, tool_calls: { 'order_1' => call }, raw_content: raw)

    expect(render([message])[:input]).to eq([raw])
  end

  it 'raises for a search call whose ID another call shares' do
    duplicate = { 'type' => 'mcp_approval_request', 'id' => 'search_1', 'name' => 'lookup_order', 'arguments' => '{}' }
    output = [client_search_item, duplicate]

    expect { parse(output) }.to raise_error(RubyLLM::Error, /Duplicate tool call ID/)
    expect do
      stream(item_event('done', client_search_item),
             { 'type' => 'response.completed', 'response' => responses_body(output) })
    end.to raise_error(RubyLLM::Error, /Duplicate tool call ID/)
  end

  it 'answers a result that loads nothing with an empty output' do
    expect(render(native_history(RubyLLM::ToolSearchResults.new))[:input].last).to eq(search_output(tools: []))
    expect(render(native_history(RubyLLM::ToolSearchResults.new(:retired)))[:input].last)
      .to eq(search_output(tools: []))
  end

  it 'drops a loaded name that is no longer registered, leaving the stored text as it is' do
    messages = native_history(RubyLLM::ToolSearchResults.new(:retired, :lookup_order))
    stored = messages.last.content.dup

    expect(render(messages)[:input].last).to eq(search_output)
    expect(messages.last.content).to eq(stored)
  end

  it 'sends attachments after the tool definitions returned by a client search' do
    image_url = 'https://example.com/order.png'
    image = RubyLLM::Attachment.new(image_url, mime_type: 'image/png')
    result = RubyLLM::Message.new(role: :tool, content: search_result_message.content, tool_call_id: 'search_1',
                                  attachments: [image])

    expect(render([pending_search_message(raw: [client_search_item]), result])[:input])
      .to eq([client_search_item, search_output,
              { role: 'user', content: [{ type: 'input_text', text: 'Attachments from tool call search_1:' },
                                        { type: 'input_image', image_url: }] }])
  end

  ['Denied by user', { error: 'search failed' }].each do |result|
    it "answers a result that is no list of tools with an empty output and its text, #{result.inspect}" do
      items = render(native_history(result))[:input]

      expect(items[-2]).to eq(search_output(tools: []))
      expect(items.last).to eq(role: 'user',
                               content: [{ type: 'input_text', text: 'Result of tool search search_1:' },
                                         { type: 'input_text', text: search_result_message(result).content }])
    end
  end

  it 'says when the search returned no output' do
    expect(render(native_history(nil))[:input].last[:content].last).to eq(type: 'input_text', text: '(no output)')
  end

  it 'answers the call a result follows, not every result' do
    messages = [*native_history, pending_search_message(name: 'lookup_order', call_id: 'order_1'),
                search_result_message(call_id: 'order_1')]
    input = render(messages)[:input]

    expect(types(input)).to eq(%w[tool_search_call tool_search_output function_call function_call_output])
    expect(input.last).to include(type: 'function_call_output', call_id: 'order_1',
                                  output: '{"loaded":["lookup_order"]}')
  end

  describe 'a search and an ordinary call of another turn that share a provider call ID' do
    def order_call = raw_function_call(name: 'lookup_order', call_id: 'call_0', arguments: '{"order_id":"42"}')

    def search_items
      [search_call_item.merge(call_id: 'call_0'), search_output(call_id: 'call_0')]
    end

    def order_items
      [{ type: 'function_call', call_id: 'call_0', name: 'lookup_order', namespace: 'lookup_order',
         arguments: '{"order_id":"42"}' },
       { type: 'function_call_output', call_id: 'call_0', output: 'Order 42 shipped' }]
    end

    def turn(name, id, arguments, content, raw: nil)
      call = RubyLLM::ToolCall.new(id:, provider_call_id: 'call_0', name:, arguments:)
      [RubyLLM::Message.new(role: :assistant, content: nil, tool_calls: { id => call }, raw_content: raw),
       RubyLLM::Message.new(role: :tool, content:, tool_call_id: id, provider_call_id: 'call_0')]
    end

    def search_turn(raw: nil)
      turn('tool_search', 'local_search', { 'query' => 'orders' }, search_result_message.content, raw:)
    end

    def order_turn(raw: nil)
      turn('lookup_order', 'local_order', { 'order_id' => '42' }, 'Order 42 shipped', raw:)
    end

    it 'renders the search first and the ordinary call after it' do
      expect(render(search_turn + order_turn)[:input]).to eq(search_items + order_items)
    end

    it 'renders the ordinary call first and the search after it' do
      expect(render(order_turn + search_turn)[:input]).to eq(order_items + search_items)
    end

    it 'replays the provider items of each turn as the call they were, in either order' do
      search = search_turn(raw: [client_search_item(call_id: 'call_0')])
      order = order_turn(raw: [order_call])
      replayed_search = [client_search_item(call_id: 'call_0'), search_items.last]
      replayed_order = [order_call, order_items.last]

      expect(render(search + order)[:input]).to eq(replayed_search + replayed_order)
      expect(render(order + search)[:input]).to eq(replayed_order + replayed_search)
    end
  end

  it 'replays the approval of a remote tool named tool_search as the approval it is' do
    approval = { 'type' => 'mcp_approval_request', 'id' => 'approval_1', 'server_label' => 'docs',
                 'name' => 'tool_search', 'arguments' => '{"query":"orders"}' }
    call = parse([approval]).tool_calls.fetch('approval_1').with_id('local_1')
    message = parse([approval]).with_tool_calls('local_1' => call)
    response = protocol.tool_approval_response(call, approved: true)

    expect(response.tool_call_id).to eq('local_1')
    expect(render([message, response])[:input])
      .to eq([approval, { type: 'mcp_approval_response', approval_request_id: 'approval_1', approve: true }])
  end

  it 'keeps a hosted search of an earlier turn when a hosted search is declared beside the client search' do
    hosted = client_search_item.merge('execution' => 'server', 'call_id' => nil)
    payload = render([pending_search_message(raw: [hosted, client_search_item]), search_result_message])
    payload[:tools] << { type: 'tool_search' }

    expect(types(protocol.send(:apply_tool_search, payload, tools)[:input]))
      .to eq(%w[tool_search_call tool_search_call tool_search_output])
  end

  it 'strips both halves of a search once the chat has no search tool and nothing is deferred' do
    payload = request(native_history, registered: { lookup_order: target })

    expect(payload[:input]).to eq([])
    expect(payload[:tools]).to eq([lookup_definition.except(:defer_loading)])
  end

  ['Denied by user', { error: 'search failed' }].each do |result|
    it "strips the text a search returned along with both halves, #{result.inspect}" do
      expect(request(native_history(result), registered: { lookup_order: target })[:input]).to eq([])
    end
  end

  it 'strips the attachments of a search result along with both halves, keeping those of other calls' do
    image = RubyLLM::Attachment.new('https://example.com/order.png', mime_type: 'image/png')
    messages = [
      pending_search_message(raw: [client_search_item]),
      RubyLLM::Message.new(role: :tool, content: search_result_message.content, tool_call_id: 'search_1',
                           attachments: [image]),
      pending_search_message(name: 'lookup_order', call_id: 'order_1'),
      RubyLLM::Message.new(role: :tool, content: 'Order 42 shipped', tool_call_id: 'order_1', attachments: [image])
    ]
    input = request(messages, registered: { lookup_order: target })[:input]

    expect(input.map { |item| item[:type] || item[:content].first[:text] })
      .to eq(['function_call', 'function_call_output', 'Attachments from tool call order_1:'])
  end

  it 'strips a search with its text and attachments from input that went through JSON' do
    image = RubyLLM::Attachment.new('https://example.com/order.png', mime_type: 'image/png')
    result = RubyLLM::Message.new(role: :tool, content: 'Denied by user', tool_call_id: 'search_1',
                                  attachments: [image])
    thanks = { 'role' => 'user', 'content' => 'Thanks' }
    inputs = [[pending_search_message(raw: [client_search_item]), result], native_history].map do |messages|
      JSON.parse(JSON.generate(render(messages)[:input])) + [thanks]
    end

    expect(inputs.first.size).to eq(5)
    expect(inputs.map { |input| protocol.send(:apply_tool_search, { input:, tools: [] })[:input] })
      .to eq([[thanks], [thanks]])
  end

  it 'keeps user messages that repeat the labels of the text and attachments stripped before them' do
    image = RubyLLM::Attachment.new('https://example.com/order.png', mime_type: 'image/png')
    result = RubyLLM::Message.new(role: :tool, content: 'Denied by user', tool_call_id: 'search_1',
                                  attachments: [image])
    labels = ['Attachments from tool call search_1:', 'Result of tool search search_1:']
    users = labels.map { |label| RubyLLM::Message.new(role: :user, content: label, attachments: [image]) }
    messages = [pending_search_message(raw: [client_search_item]), result, *users]

    expect(request(messages, registered: { lookup_order: target })[:input].map { |item| item[:content].first[:text] })
      .to eq(labels)
  end

  it 'keeps a user message that repeats a label of a stripped search later in the conversation' do
    image = RubyLLM::Attachment.new('https://example.com/order.png', mime_type: 'image/png')
    users = [RubyLLM::Message.new(role: :user, content: 'Thanks'),
             RubyLLM::Message.new(role: :user, content: 'Attachments from tool call search_1:', attachments: [image])]

    expect(request([*native_history, *users], registered: { lookup_order: target })[:input])
      .to eq([{ role: 'user', content: 'Thanks' },
              { role: 'user', content: [{ type: 'input_text', text: 'Attachments from tool call search_1:' },
                                        { type: 'input_image', image_url: 'https://example.com/order.png' }] }])
  end

  it 'keeps a user message that repeats a label after a stripped search call that has no output' do
    image = RubyLLM::Attachment.new('https://example.com/order.png', mime_type: 'image/png')
    user = RubyLLM::Message.new(role: :user, content: 'Attachments from tool call search_1:', attachments: [image])
    messages = [pending_search_message(raw: [client_search_item]), user]

    expect(request(messages, registered: { lookup_order: target })[:input])
      .to eq([{ role: 'user', content: [{ type: 'input_text', text: 'Attachments from tool call search_1:' },
                                        { type: 'input_image', image_url: 'https://example.com/order.png' }] }])
  end

  it 'keeps an assistant message that repeats a label right after a stripped search output' do
    reply = RubyLLM::Message.new(role: :assistant, content: 'Result of tool search search_1:')

    expect(request([*native_history, reply], registered: { lookup_order: target })[:input])
      .to eq([{ role: 'assistant', content: [{ type: 'output_text', text: 'Result of tool search search_1:' }] }])
  end

  it 'keeps both halves beside the hosted search once the chat has no search tool and a tool is deferred' do
    payload = request(native_history, registered: { lookup_order: tools[:lookup_order] })

    expect(types(payload[:input])).to eq(%w[tool_search_call tool_search_output])
    expect(payload[:tools]).to eq([lookup_definition, { type: 'tool_search' }])
  end

  it 'keeps both halves beside the hosted search when an ordinary tool has taken the name tool_search' do
    ordinary = Class.new(RubyLLM::Tool) do
      def self.tool_name = 'tool_search'
      def execute(query:) = query
    end
    payload = request(native_history, registered: { tool_search: ordinary.new, lookup_order: tools[:lookup_order] })

    expect(payload[:input]).to eq([client_search_item, search_output])
    expect(payload[:tools].map { |tool| tool.slice(:type, :name) })
      .to eq([{ type: 'function', name: 'tool_search' }, { type: 'function', name: 'lookup_order' },
              { type: 'tool_search' }])
  end

  it 'forces the search tool by type, where it forces another tool by name' do
    expect(render(tool_prefs: { choice: :tool_search })[:tool_choice]).to eq(type: 'tool_search')
    expect(render(tool_prefs: { choice: :lookup_order })[:tool_choice]).to eq(type: 'function', name: :lookup_order)
  end

  it 'counts tokens with the input and tools of the request' do
    messages = [pending_search_message, search_result_message]
    openai = RubyLLM::Providers::OpenAI::Responses.allocate
    rendered = openai.send(:render_payload, messages, tools:, model:, temperature: nil)
    requested = openai.send(:apply_tool_search, rendered, tools)
    counted = openai.send(:render_count_tokens_payload, messages, model:, tools:)

    expect(counted).to eq(requested.slice(*RubyLLM::Protocols::Responses::TokenCounting::COUNT_TOKENS_KEYS))
    expect(types(counted[:input])).to eq(%w[tool_search_call tool_search_output])
  end

  it 'renders repeatedly without changing the messages' do
    messages = [pending_search_message, search_result_message]
    original = messages.map(&:to_h)
    first = render(messages)

    expect(render(messages)).to eq(first)
    expect(messages.map(&:to_h)).to eq(original)
  end

  it 'assembles one complete search call from a streamed response' do
    streamed = stream(item_event('added', started_search_item), item_event('done', client_search_item),
                      { 'type' => 'response.completed', 'response' => responses_body([client_search_item]) })

    expect(streamed.tool_calls.values).to contain_exactly(
      have_attributes(name: 'tool_search', provider_call_id: 'search_1', arguments: { 'query' => 'orders' })
    )
    expect(streamed.raw_content).to eq([client_search_item])
  end

  it 'raises for a streamed search the response was cut off while writing' do
    body = responses_body([started_search_item]).merge('status' => 'incomplete',
                                                       'incomplete_details' => { 'reason' => 'max_output_tokens' })

    expect { stream(item_event('added', started_search_item), { 'type' => 'response.incomplete', 'response' => body }) }
      .to raise_error(RubyLLM::ToolCallTruncatedError)
  end

  it 'reports a client search as a tool-call stop, synchronously and streamed' do
    accumulator = RubyLLM::Protocol::StreamAccumulator.new
    accumulator.add(protocol.send(:build_chunk, 'type' => 'response.completed',
                                                'response' => responses_body([client_search_item])))

    expect(parse([client_search_item]).finish_reason).to eq(:tool_calls)
    expect(accumulator.to_message(nil).finish_reason).to eq(:tool_calls)
  end
end
