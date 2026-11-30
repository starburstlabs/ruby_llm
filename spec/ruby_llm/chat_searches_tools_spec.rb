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
end
