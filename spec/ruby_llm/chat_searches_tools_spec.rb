# frozen_string_literal: true

require 'spec_helper'
require_relative '../support/search_tool_helpers'

RSpec.describe RubyLLM::Chat do
  include_context 'with a search tool'

  let(:openai) { described_class.new(model: model_for(:openai), provider: :openai) }
  let(:chat) { openai.with_tools(search_tool, target, defer: true) }

  it 'offers the search tool only while a tool is deferred, without recursing' do
    plain = openai.with_tools(search_tool, target)

    expect(plain.tools.keys).to eq([:lookup_order])
    expect(plain.with_tools(target, defer: true).tools.keys).to eq(%i[lookup_order tool_search])
  end

  it 'registers the search tool after the tools it searches' do
    openai.with_tools(target, defer: true).with_tools(search_tool)

    expect(openai.tools).to eq(lookup_order: target, tool_search: search_tool)
    expect(openai.deferred_tools).to eq(lookup_order: target)
  end

  it 'names the search tool to a model that calls a tool it has not loaded' do
    call = RubyLLM::ToolCall.new(id: 'call_1', name: 'lookup_orders', arguments: {})
    chat.add_message(role: :assistant, content: nil, tool_calls: { call.id => call })
    chat.run_tools

    expect(chat.messages.last.content).to include('Did you mean `lookup_order`?', 'Find tools with `tool_search`.')
  end

  describe 'on a provider with tool search' do
    def event_stream(events)
      { status: 200, headers: { 'Content-Type' => 'text/event-stream' },
        body: events.map { |event| "data: #{JSON.generate(event)}\n\n" }.join }
    end

    def response_stream(body)
      events = body.fetch('output').each_with_index.flat_map do |item, index|
        delta = if item['type'] == 'function_call'
                  { 'type' => 'response.function_call_arguments.delta', 'delta' => item['arguments'] }
                elsif item['type'] == 'message'
                  { 'type' => 'response.output_text.delta', 'delta' => item['content'].first['text'] }
                end
        [{ 'type' => 'response.output_item.added', 'item' => item }, delta,
         { 'type' => 'response.output_item.done', 'item' => item }].compact.map do |event|
          event.merge('output_index' => index)
        end
      end
      event_stream(events + [{ 'type' => 'response.completed', 'response' => body }])
    end

    def anthropic_stream(body)
      block = body.fetch('content').first
      start = block['type'] == 'tool_use' ? block.merge('input' => {}) : block.merge('text' => '')
      delta = if block['type'] == 'tool_use'
                { 'type' => 'input_json_delta', 'partial_json' => JSON.generate(block['input']) }
              else
                { 'type' => 'text_delta', 'text' => block['text'] }
              end
      event_stream([
                     { 'type' => 'message_start', 'message' => body.merge('content' => [], 'stop_reason' => nil) },
                     { 'type' => 'content_block_start', 'index' => 0, 'content_block' => start },
                     { 'type' => 'content_block_delta', 'index' => 0, 'delta' => delta },
                     { 'type' => 'content_block_stop', 'index' => 0 },
                     { 'type' => 'message_delta', 'delta' => { 'stop_reason' => body['stop_reason'] },
                       'usage' => { 'output_tokens' => 3 } },
                     { 'type' => 'message_stop' }
                   ])
    end

    def stub_replies(url, replies)
      requests = []
      stub_request(:post, url).to_return do |request|
        requests << JSON.parse(request.body)
        replies.shift || raise("Unexpected request to #{url} after scripted replies were exhausted")
      end
      requests
    end

    def ask(chat, stream)
      stream ? chat.ask('Find order 42') { |_chunk| nil } : chat.ask('Find order 42')
    end

    [false, true].each do |stream|
      context "with streaming #{stream}" do
        it 'searches, loads, and calls a tool through Responses', :aggregate_failures do
          replies = %w[search target answer].map do |step|
            stream ? response_stream(fixture(:responses, step)) : json_response(fixture(:responses, step))
          end
          requests = stub_replies('https://api.openai.com/v1/responses', replies)

          reply = ask(chat, stream)

          expect(reply.content).to eq('Order 42 shipped')
          expect(search_tool.queries).to eq(['orders'])
          expect(requests.map { |request| request['tools'].map { |tool| tool.except('description', 'parameters') } })
            .to eq([[{ 'type' => 'function', 'name' => 'lookup_order', 'strict' => false, 'defer_loading' => true },
                     { 'type' => 'tool_search', 'execution' => 'client' }]] * 3)
          expect(requests[1]['input'].last).to eq(JSON.parse(search_output.to_json))
          expect(requests[2]['input'].last(2)).to eq(
            [{ 'type' => 'function_call', 'call_id' => 'order_1', 'name' => 'lookup_order',
               'namespace' => 'lookup_order', 'arguments' => '{"order_id":"42"}' },
             { 'type' => 'function_call_output', 'call_id' => 'order_1', 'output' => 'Order 42 shipped' }]
          )
        end

        it 'searches, loads, and calls a tool through Anthropic', :aggregate_failures do
          chat.with_model(model_for(:anthropic), provider: :anthropic)
          replies = %w[search target answer].map do |step|
            stream ? anthropic_stream(fixture(:anthropic, step)) : json_response(fixture(:anthropic, step))
          end
          requests = stub_replies('https://api.anthropic.com/v1/messages', replies)

          reply = ask(chat, stream)

          expect(reply.content).to eq('Order 42 shipped')
          expect(search_tool.queries).to eq(['orders'])
          expect(requests.map { |request| request['tools'].map { |tool| tool.slice('name', 'defer_loading') } })
            .to eq([[{ 'name' => 'lookup_order', 'defer_loading' => true }, { 'name' => 'tool_search' }]] * 3)
          expect(requests[1]['messages'].last['content']).to eq(
            [{ 'type' => 'tool_result', 'tool_use_id' => 'search_1',
               'content' => [{ 'type' => 'tool_reference', 'tool_name' => 'lookup_order' }] }]
          )
          expect(requests[2]['messages'].last['content']).to eq(
            [{ 'type' => 'tool_result', 'tool_use_id' => 'order_1',
               'content' => [{ 'type' => 'text', 'text' => 'Order 42 shipped' }] }]
          )
        end
      end
    end

    describe 'a search beside ordinary calls in one response' do
      let(:ran) { [] }
      let(:chat) do
        openai.with_tools(search_tool, step('FirstStep'), step('SecondStep')).with_tools(target, defer: true)
      end
      let(:started_search) { client_search_item(arguments: {}).merge('status' => 'in_progress') }
      let(:approval) do
        { 'type' => 'mcp_approval_request', 'id' => 'approval_1', 'name' => 'check_status',
          'server_label' => 'status', 'arguments' => '{"order_id":"42"}' }
      end

      def step(name)
        ran = self.ran
        stub_const(name, Class.new(RubyLLM::Tool) do
          define_method(:execute) do
            ran << name
            "#{name} ran"
          end
        end).new
      end

      def step_call(name) = { 'type' => 'function_call', 'call_id' => name, 'name' => name, 'arguments' => '{}' }

      def reply_with(stream, *output)
        [responses_body(output), fixture(:responses, :answer)].map do |body|
          stream ? response_stream(body) : json_response(body)
        end
      end

      def results
        chat.messages.select(&:tool_result?).to_h { |message| [message.provider_call_id, message.content] }
      end

      [false, true].each do |stream|
        { 'first' => %w[search_1 first_step second_step],
          'between them' => %w[first_step search_1 second_step] }.each do |place, order|
          it "caps the calls in the order of the response, the search #{place}, with streaming #{stream}",
             :aggregate_failures do
            items = { 'search_1' => client_search_item, 'first_step' => step_call('first_step'),
                      'second_step' => step_call('second_step') }
            stub_replies('https://api.openai.com/v1/responses', reply_with(stream, *items.values_at(*order)))

            ask(chat.with_tool_options(calls: 2, concurrency: false), stream)

            expect(chat.messages.find(&:tool_call?).tool_calls.values.map(&:provider_call_id)).to eq(order)
            expect([search_tool.queries, ran]).to eq([['orders'], ['FirstStep']])
            expect(results).to match(
              'search_1' => '{"loaded":["lookup_order"]}', 'first_step' => 'FirstStep ran',
              'second_step' => a_string_including('too many tool calls in one answer (2 at most)')
            )
          end
        end

        it "holds the calls after an exclusive search that waits for approval, with streaming #{stream}",
           :aggregate_failures do
          FindTools.exclusive
          FindTools.requires_approval
          stub_replies('https://api.openai.com/v1/responses',
                       reply_with(stream, client_search_item, step_call('first_step')))

          ask(chat.with_tool_options(concurrency: false), stream)

          expect(ran).to eq([])
          expect(chat.pending_questions.map { |question| question.tool_call.provider_call_id }).to eq(['search_1'])
        end
      end

      def item_event(step, item, index)
        { 'type' => "response.output_item.#{step}", 'output_index' => index, 'item' => item }
      end

      def completed(*output) = { 'type' => 'response.completed', 'response' => responses_body(output) }

      def cut_off(*output)
        body = responses_body(output).merge('status' => 'incomplete',
                                            'incomplete_details' => { 'reason' => 'max_output_tokens' })
        { 'type' => 'response.incomplete', 'response' => body }
      end

      def stream_events(*events, url: 'https://api.openai.com/v1/responses')
        stub_replies(url, [event_stream(events), response_stream(fixture(:responses, :answer))])
      end

      def call_ids = chat.messages.find(&:tool_call?).tool_calls.map(&:provider_call_id)

      it 'raises for a streamed call the response was cut off while writing, after a search' do
        cut = step_call('first_step').merge('arguments' => '')
        stream_events(item_event('added', started_search, 0), item_event('done', client_search_item, 0),
                      item_event('added', cut, 1), cut_off(client_search_item, cut))

        expect { ask(chat, true) }.to raise_error(RubyLLM::ToolCallTruncatedError)
      end

      it 'raises for a streamed call the response was cut off while writing, started before a search finished' do
        cut = step_call('first_step').merge('arguments' => '')
        stream_events(item_event('added', started_search, 0), item_event('added', cut, 1),
                      item_event('done', client_search_item, 0), cut_off(client_search_item, cut))

        expect { ask(chat, true) }.to raise_error(RubyLLM::ToolCallTruncatedError)
      end

      it 'searches with the arguments the item streamed, not those of the finished response', :aggregate_failures do
        drafted = client_search_item(arguments: { 'query' => 'drafts' }).merge('status' => 'in_progress')
        stream_events(item_event('added', drafted, 0), completed(client_search_item))

        expect(ask(chat, true).content).to eq('Order 42 shipped')
        expect(search_tool.queries).to eq(['drafts'])
      end

      it 'raises for two streamed searches that share a call ID' do
        again = client_search_item(arguments: { 'query' => 'refunds' }).merge('id' => 'item_2')
        stream_events(item_event('done', client_search_item, 0), item_event('done', again, 1))

        expect { ask(chat, true) }
          .to raise_error(RubyLLM::Error, 'Duplicate tool call ID in one response: "search_1"')
      end

      it 'raises for an approval request that shares the call ID of a streamed search' do
        stream_events(item_event('done', client_search_item, 0), completed(approval.merge('id' => 'search_1')))

        expect { ask(chat, true) }
          .to raise_error(RubyLLM::Error, 'Duplicate tool call ID in one response: "search_1"')
      end

      it 'keeps the order of the response when its streamed items finish out of order' do
        first = step_call('first_step')
        stream_events(item_event('added', started_search, 0), item_event('added', first.merge('arguments' => ''), 1),
                      item_event('done', first, 1), item_event('done', client_search_item, 0),
                      completed(client_search_item, first))

        ask(chat, true)

        expect(call_ids).to eq(%w[search_1 first_step])
      end

      def perplexity_stream_events(*events)
        chat.with_model(model_for(:perplexity), provider: :perplexity)
        stream_events(*events, url: 'https://api.perplexity.ai/v1/agent')
      end

      it 'makes no call of a search a dialect that adds each call as it finishes never saw finish',
         :aggregate_failures do
        requests = perplexity_stream_events(item_event('added', started_search, 0))

        reply = ask(chat, true)

        expect(reply.tool_calls.to_h).to eq({})
        expect(requests.size).to eq(1)
      end

      it 'calls a finished search without arguments when such a dialect is cut off after it', :aggregate_failures do
        finished = client_search_item(arguments: {})
        text = { 'type' => 'message', 'role' => 'assistant', 'status' => 'incomplete',
                 'content' => [{ 'type' => 'output_text', 'text' => 'Part' }] }
        requests = perplexity_stream_events(
          item_event('added', started_search, 0), item_event('done', finished, 0),
          { 'type' => 'response.output_text.delta', 'output_index' => 1, 'content_index' => 0, 'delta' => 'Part' },
          cut_off(finished, text)
        )

        ask(chat, true)

        expect(chat.messages.find(&:tool_call?).tool_calls.map { |call| [call.provider_call_id, call.arguments] })
          .to eq([['search_1', {}]])
        expect(chat.messages.map(&:role)).to eq(%i[user assistant tool assistant])
        expect(requests.size).to eq(2)
      end

      it 'calls a search and a function in the order such a dialect finished them', :aggregate_failures do
        first = step_call('first_step')
        perplexity_stream_events(item_event('added', first, 0), item_event('added', started_search, 1),
                                 item_event('done', client_search_item, 1), item_event('done', first, 0),
                                 completed(first, client_search_item))

        ask(chat.with_tool_options(concurrency: false), true)

        expect(call_ids).to eq(%w[search_1 first_step])
        expect([search_tool.queries, ran]).to eq([['orders'], ['FirstStep']])
      end

      it 'caps the calls in the order of the response when a dialect adds each call as it finishes',
         :aggregate_failures do
        first = step_call('first_step')
        second = step_call('second_step')
        perplexity_stream_events(item_event('added', first, 0), item_event('added', second, 1),
                                 item_event('added', started_search, 2), item_event('done', first, 0),
                                 item_event('done', second, 1), item_event('done', client_search_item, 2),
                                 completed(first, second, client_search_item))

        ask(chat.with_tool_options(calls: 2, concurrency: false), true)

        expect(call_ids).to eq(%w[first_step second_step search_1])
        expect([search_tool.queries, ran]).to eq([[], %w[FirstStep SecondStep]])
        expect(results['search_1']).to include('too many tool calls in one answer (2 at most)')
      end
    end

    it 'answers a declined search with no tools and the refusal' do
      FindTools.requires_approval
      stub_replies('https://api.openai.com/v1/responses', [json_response(fixture(:responses, :search))])
      chat.ask('Find order 42')
      chat.decline(chat.pending_questions.find(&:approval?))
      chat.run_tools

      expect(search_tool.queries).to eq([])
      expect(chat.render[:input].last(2)).to eq(
        [search_output(tools: []),
         { role: 'user', content: [{ type: 'input_text', text: 'Result of tool search search_1:' },
                                   { type: 'input_text',
                                     text: '{"error":"The user denied the tool_search tool call."}' }] }]
      )
    end

    it 'answers a search called with the wrong arguments with no tools and the error' do
      search = fixture(:responses, :search)
      search['output'].first['arguments'] = {}
      requests = stub_replies('https://api.openai.com/v1/responses',
                              [json_response(search), json_response(fixture(:responses, :answer))])

      chat.ask('Find order 42')

      expect(search_tool.queries).to eq([])
      expect(requests.last['input'].last(2)).to eq(
        [JSON.parse(search_output(tools: []).to_json),
         { 'role' => 'user',
           'content' => [{ 'type' => 'input_text', 'text' => 'Result of tool search search_1:' },
                         { 'type' => 'input_text',
                           'text' => '{"error":"Invalid tool arguments: missing keyword: query"}' }] }]
      )
    end
  end

  describe 'on a provider without tool search' do
    let(:chat) do
      described_class.new(model: model_for(:gemini), provider: :gemini).with_tools(search_tool, target, defer: true)
    end

    def declared(chat)
      chat.render[:tools].flat_map { |tool| tool[:functionDeclarations] }.map { |declaration| declaration[:name] }
    end

    it 'offers the search tool in place of the built-in tool_search' do
      chat.add_message(role: :user, content: 'Hi')

      expect(chat.tools.keys).to eq(%i[lookup_order tool_search])
      expect(declared(chat)).to eq(%w[tool_search])
    end

    it 'appends the tools the search loaded, after the others' do
      chat.add_message(role: :user, content: 'Find order 42')
      chat.add_message(pending_search_message)
      chat.run_tools

      expect(declared(chat)).to eq(%w[tool_search lookup_order])
    end

    it 'keeps a search result whole when the file store saves long results as files' do
      chat.with_file_store(:memory, inline_limit: 10)
      chat.add_message(role: :user, content: 'Find order 42')
      chat.add_message(pending_search_message)
      chat.run_tools

      expect(chat.messages.last.content).to eq('{"loaded":["lookup_order"]}')
      expect(declared(chat)).to eq(%w[list_files read_file search_files write_file edit_file tool_search lookup_order])
    end

    it 'keeps a search result whole when a context budget cuts long results' do
      chat.with_context_budget(window: 1_000, per_result: 0.01)
      chat.add_message(role: :user, content: 'Find order 42')
      chat.add_message(pending_search_message)
      chat.run_tools

      expect(chat.messages.last.content).to eq('{"loaded":["lookup_order"]}')
      expect(declared(chat)).to eq(%w[tool_search lookup_order])
    end

    it 'saves long text a search returns in place of results as a file, like any result' do
      search_tool.result = 'No tool matches. ' * 20
      chat.with_file_store(:memory, inline_limit: 10)
      chat.add_message(pending_search_message)
      chat.run_tools

      expect(chat.messages.last.spilled_path).to eq('results/tool_search-search1.txt')
      expect(chat.file_store.read('results/tool_search-search1.txt')).to eq('No tool matches. ' * 20)
    end

    it 'cuts long text a search returns in place of results under a context budget, like any result' do
      search_tool.result = 'x' * 3_600
      chat.with_context_budget(window: 1_000, per_result: 0.2)
      chat.add_message(pending_search_message)
      chat.run_tools

      expect(chat.messages.last.content)
        .to eq("#{'x' * 200}\n\n[Result truncated: 200 of 3600 characters shown. " \
               'Ask for a narrower query or the next page.]')
    end

    it 'still loads what the built-in tool_search found before the search tool was registered' do
      call = RubyLLM::ToolCall.new(id: 'search_0', name: 'tool_search', arguments: { 'query' => 'orders' })
      chat.add_message(role: :user, content: 'Hi')
      chat.add_message(role: :assistant, content: nil, tool_calls: { call.id => call })
      chat.add_message(role: :tool, content: { loaded: %w[lookup_order], tools: [] }.to_json, tool_call_id: 'search_0')

      expect(declared(chat)).to eq(%w[tool_search lookup_order])
    end

    it 'ignores search-shaped content from an unregistered tool, but loads called targets' do
      chat.add_message(role: :user, content: 'Hi')
      chat.add_message(pending_search_message(name: 'lookup_customer'))
      chat.add_message(search_result_message)

      expect(declared(chat)).to eq(%w[tool_search])

      call = RubyLLM::ToolCall.new(id: 'order_1', name: 'lookup_order', arguments: { 'order_id' => '42' })
      chat.add_message(role: :assistant, content: nil, tool_calls: { call.id => call })
      chat.add_message(role: :tool, content: 'Order 42 shipped', tool_call_id: 'order_1')

      expect(declared(chat)).to eq(%w[tool_search lookup_order])
    end

    it 'counts tokens with the tools of the request' do
      counted = nil
      stub_request(:post, /:countTokens/).to_return do |request|
        counted = JSON.parse(request.body)
        { status: 200, headers: { 'Content-Type' => 'application/json' }, body: { totalTokens: 7 }.to_json }
      end
      chat.add_message(role: :user, content: 'Find order 42')
      chat.add_message(pending_search_message)
      chat.run_tools
      chat.count_tokens

      declarations = counted.dig('generateContentRequest', 'tools').flat_map { |tool| tool['functionDeclarations'] }
      expect(declarations.map { |declaration| declaration['name'] }).to eq(%w[tool_search lookup_order])
    end
  end

  it 'takes the place of the built-in tool_search on Chat Completions and appends what it loaded' do
    chat.with_model(model_for(:openai), provider: :openai, protocol: :chat_completions)
    chat.add_message(role: :user, content: 'Find order 42')
    chat.add_message(pending_search_message)
    chat.run_tools
    payload = chat.render

    expect(payload[:tools].map { |tool| tool.dig(:function, :name) }).to eq(%w[tool_search lookup_order])
    expect(payload[:tools].map { |tool| tool[:type] }).to eq(%w[function function])
    expect(payload.to_json).not_to include('defer_loading', 'tool_search_call')
    expect(payload[:messages].last[:content]).to eq('{"loaded":["lookup_order"]}')
  end

  it 'tells a search from a later ordinary call that reuses its provider call ID' do
    calls = [RubyLLM::ToolCall.new(id: 'call_0', name: 'tool_search', arguments: { 'query' => 'orders' }),
             RubyLLM::ToolCall.new(id: 'call_0', name: 'lookup_order', arguments: { 'order_id' => '42' })]
    calls.each do |call|
      chat.add_message(role: :assistant, content: nil, tool_calls: [call])
      chat.run_tools
    end

    expect(chat.render[:input]).to eq(
      [search_call_item.merge(call_id: 'call_0'), search_output(call_id: 'call_0'),
       { type: 'function_call', call_id: 'call_0', name: 'lookup_order', namespace: 'lookup_order',
         arguments: '{"order_id":"42"}' },
       { type: 'function_call_output', call_id: 'call_0', output: 'Order 42 shipped' }]
    )
  end

  it 'sends the search tool as a plain function on xAI' do
    grok = described_class.new(model: model_for(:xai), provider: :xai).with_tools(search_tool, target, defer: true)
    grok.add_message(role: :user, content: 'Hi')
    tools = grok.render[:tools]

    expect(tools.map { |tool| tool.slice(:type, :name) }).to eq([{ type: 'function', name: 'tool_search' }])
    expect(tools.to_json).not_to include('defer_loading', 'execution')
  end
end
