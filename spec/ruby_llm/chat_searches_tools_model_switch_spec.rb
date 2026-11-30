# frozen_string_literal: true

require 'spec_helper'
require_relative '../support/search_tool_helpers'

RSpec.describe RubyLLM::Chat do
  include_context 'with a search tool'

  def searched_on(provider, model, url)
    chat = described_class.new(model:, provider:).with_tools(search_tool, target, defer: true)
    stub_request(:post, url).to_return(json_response(fixture(provider == :openai ? :responses : provider, :search)))
    chat.ask_later('Find order 42')
    chat.generate
    chat.run_tools
    chat
  end

  def searched_on_openai
    searched_on(:openai, model_for(:openai, :tool_namespace), 'https://api.openai.com/v1/responses')
  end

  it 'keeps the provider items for another model of the same provider' do
    input = searched_on_openai.with_model(model_for(:openai)).render[:input]

    expect(input.drop(1)).to eq([fixture(:responses, :search)['output'].first, search_output])
  end

  it 'renders a search made on Responses as a call and references on Anthropic' do
    payload = searched_on_openai.with_model(model_for(:anthropic), provider: :anthropic).render

    expect(payload[:messages].drop(1)).to eq(
      [{ role: 'assistant',
         content: [{ type: 'tool_use', id: 'search_1', name: 'tool_search', input: { 'query' => 'orders' } }] },
       { role: 'user',
         content: [{ type: 'tool_result', tool_use_id: 'search_1',
                     content: [{ type: 'tool_reference', tool_name: 'lookup_order' }] }] }]
    )
  end

  it 'renders a search made on Anthropic as a search call and its output on Responses' do
    chat = searched_on(:anthropic, model_for(:anthropic), 'https://api.anthropic.com/v1/messages')

    expect(chat.with_model(model_for(:openai), provider: :openai).render[:input].drop(1))
      .to eq([search_call_item, search_output])
  end

  describe 'a search made on OpenAI, on xAI' do
    let(:image) { RubyLLM::Attachment.new('https://example.com/order.png', mime_type: 'image/png') }
    let(:function_items) do
      [{ type: 'function_call', call_id: 'search_1', name: 'tool_search', arguments: '{"query":"orders"}' },
       { type: 'function_call_output', call_id: 'search_1', output: 'Nothing matched' },
       { role: 'user', content: [{ type: 'input_text', text: 'Attachments from tool call search_1:' },
                                 { type: 'input_image', image_url: 'https://example.com/order.png' }] }]
    end

    before { search_tool.result = ['Nothing matched', image] }

    it 'renders as a function call with its text and attachment' do
      payload = searched_on_openai.with_model(model_for(:xai), provider: :xai).render

      expect(payload[:tools].map { |tool| tool.slice(:type, :name) }).to eq([{ type: 'function', name: 'tool_search' }])
      expect(payload[:input].drop(1)).to eq(function_items)
    end

    it 'renders the same from a transcript restored without its usage, which keeps the provider items' do
      grok = described_class.new(model: model_for(:xai), provider: :xai).with_tools(search_tool, target, defer: true)
      searched_on_openai.messages.each { |message| grok.add_message(message.to_h) }

      expect(grok.messages[1].raw_content).to eq([fixture(:responses, :search)['output'].first])
      expect(grok.render[:input].drop(1)).to eq(function_items)
    end
  end

  it 'loads the same tools on a provider without tool search, and natively again after it' do
    chat = searched_on_openai.with_model(model_for(:gemini), provider: :gemini)
    gemini = chat.render

    expect(gemini[:tools].flat_map { |tool| tool[:functionDeclarations] }.map { |declaration| declaration[:name] })
      .to eq(%w[tool_search lookup_order])
    expect(gemini.to_json).not_to include('tool_search_call', 'defer_loading')

    chat.with_model(model_for(:openai), provider: :openai)

    expect(chat.render[:input].last).to eq(search_output)
  end
end
