# frozen_string_literal: true

require 'spec_helper'
require_relative '../support/search_tool_helpers'

RSpec.describe RubyLLM::Batch do
  include_context 'with a search tool'

  let(:chat) do
    RubyLLM.chat(model: model_for(:openai), provider: :openai).with_tools(search_tool, target, defer: true)
           .ask_later('Find order 42')
  end

  def collect(output)
    jsonl = JSON.generate(custom_id: '0', response: { status_code: 200, body: responses_body(output) })
    stub_request(:get, 'https://api.openai.com/v1/batches/batch_search')
      .to_return(json_response('id' => 'batch_search', 'status' => 'completed',
                               'endpoint' => '/v1/responses', 'output_file_id' => 'file_search'))
    allow(chat.provider).to receive(:download_file).with('file_search').and_return("#{jsonl}\n")
    described_class.new(provider: chat.provider, chats: [chat], id: 'batch_search', batch_protocol: :responses,
                        raw_status: 'completed', completed: true)
  end

  it 'delivers a search the model asked for as a call to the search tool, which the chat runs and answers' do
    message = collect([client_search_item]).messages.first
    call = message.tool_calls.values.sole

    expect(call).to have_attributes(name: 'tool_search', namespace: nil, provider_call_id: 'search_1',
                                    arguments: { 'query' => 'orders' })
    expect(message.raw_content).to eq([client_search_item])

    chat.run_tools

    expect(search_tool.queries).to eq(['orders'])
    expect(chat.messages.last).to have_attributes(content: '{"loaded":["lookup_order"]}', tool_call_id: call.id)
    expect(chat.render[:input].drop(1)).to eq([client_search_item, search_output])
  end

  it 'runs a delivered search once the chat registers its tools again' do
    chat.with_tools(nil)
    collect([client_search_item]).messages

    chat.with_tools(search_tool, target, defer: true)
    chat.run_tools

    expect(search_tool.queries).to eq(['orders'])
    expect(chat.messages.last.content).to eq('{"loaded":["lookup_order"]}')
  end

  it 'runs a namespaced tool the search loaded' do
    LookupOrder.namespace 'catalog'
    search_tool.result = RubyLLM::ToolSearchResults.new(:catalog_lookup_order)
    collect([client_search_item]).messages
    chat.run_tools
    call = { 'type' => 'function_call', 'id' => 'item_order', 'call_id' => 'order_1', 'name' => 'lookup_order',
             'namespace' => 'catalog', 'arguments' => '{"order_id":"42"}', 'status' => 'completed' }

    message = collect([call]).messages.first
    chat.run_tools

    expect(message.tool_calls.values.sole).to have_attributes(name: 'lookup_order', namespace: 'catalog',
                                                              provider_call_id: 'order_1')
    expect(chat.messages.last.content).to eq('Order 42 shipped')
  end

  it 'waits for the approval of a search tool that requires one' do
    FindTools.requires_approval
    collect([client_search_item]).messages
    chat.run_tools
    question = chat.pending_questions.sole

    expect(search_tool.queries).to eq([])
    expect(question.tool_call).to have_attributes(name: 'tool_search', provider_call_id: 'search_1')

    chat.approve(question)
    chat.run_tools

    expect(search_tool.queries).to eq(['orders'])
    expect(chat.messages.last.content).to eq('{"loaded":["lookup_order"]}')
  end
end
