# frozen_string_literal: true

require 'rails_helper'
require_relative '../../support/search_tool_helpers'

RSpec.describe RubyLLM::ActiveRecord::ChatMethods do
  include_context 'with a search tool'

  let(:call_id) { "search_#{SecureRandom.hex(6)}" }
  let(:chat) { Chat.create!(model: model_for(:openai)).with_tools(search_tool, target, defer: true) }

  def reloaded(record = chat)
    Chat.find(record.id).with_tools(search_tool, target, defer: true)
  end

  def delivered_search
    protocol = RubyLLM::Protocols::Responses.allocate
    protocol.send(:parse_completion_body, responses_body([client_search_item(call_id:)]), raw: nil)
  end

  it 'persists a search and its result, and replays them after a reload' do
    chat.add_message(pending_search_message(call_id:))
    chat.run_tools
    messages = reloaded.to_llm.messages

    expect(messages.first.tool_calls.fetch(call_id)).to have_attributes(name: 'tool_search',
                                                                        arguments: { 'query' => 'orders' })
    expect(messages.last).to have_attributes(content: '{"loaded":["lookup_order"]}', tool_call_id: call_id)
    expect(reloaded.render[:input]).to eq([search_call_item.merge(call_id:), search_output(call_id:)])
  end

  it 'runs a stored search once the chat registers its tools' do
    unconfigured = Chat.create!(model: model_for(:openai))
    unconfigured.add_completion(delivered_search)

    reloaded(unconfigured).run_tools

    expect(RubyLLM::ActiveRecord::ToolCall.find_by!(provider_call_id: call_id).name).to eq('tool_search')
    expect(search_tool.queries).to eq(['orders'])
    expect(reloaded(unconfigured).render[:input])
      .to eq([client_search_item(call_id:), search_output(call_id:)])
  end

  it 'runs a stored search that requires approval after it is approved and the chat reloaded' do
    FindTools.requires_approval
    chat.add_completion(delivered_search)
    waiting = reloaded
    waiting.run_tools
    question = waiting.pending_questions.sole

    expect(search_tool.queries).to eq([])
    expect(question.tool_call).to have_attributes(name: 'tool_search', provider_call_id: call_id)

    waiting.approve(question)
    reloaded.run_tools

    expect(search_tool.queries).to eq(['orders'])
    expect(reloaded.render[:input]).to eq([client_search_item(call_id:), search_output(call_id:)])
  end
end
