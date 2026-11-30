# frozen_string_literal: true

require 'spec_helper'
require_relative '../support/search_tool_helpers'

RSpec.describe RubyLLM::Chat, :live do
  include_context 'with a search tool'

  let(:question) { 'First search for an order lookup tool, then use it to check order 42. What is its status?' }

  def provider_key(provider)
    provider == :bedrock ? 'AWS_ACCESS_KEY_ID' : "#{provider.to_s.upcase}_API_KEY"
  end

  def calls(chat)
    chat.messages.select(&:tool_call?).flat_map { |message| message.tool_calls.values }
        .map { |call| [call.name, call.arguments] }
  end

  shared_examples 'a search tool' do |query|
    let(:chat) { described_class.new(model:, provider:).with_tools(search_tool, target, defer: true) }

    it 'loads the tool the model then calls' do
      response = chat.ask(question)

      expect(search_tool.queries).to eq([query])
      expect(calls(chat)).to eq([['tool_search', { 'query' => query }], ['lookup_order', { 'order_id' => '42' }]])
      expect(chat.messages.select(&:tool_result?).map(&:content))
        .to eq(['{"loaded":["lookup_order"]}', 'Order 42 shipped'])
      expect(response.content.downcase).to include('shipped')
    end

    it 'loads the tool the model then calls while streaming' do
      chunks = []

      response = chat.ask(question) { |chunk| chunks << chunk }

      expect(search_tool.queries).to eq([query])
      expect(calls(chat)).to eq([['tool_search', { 'query' => query }], ['lookup_order', { 'order_id' => '42' }]])
      expect(chat.messages.select(&:tool_result?).map(&:content))
        .to eq(['{"loaded":["lookup_order"]}', 'Order 42 shipped'])
      expect(chunks.filter_map(&:content).join).to end_with(response.content)
    end
  end

  describe 'on a provider with tool search' do
    each_model(TOOL_SEARCH_MODELS) do |provider, model|
      context "with #{provider}/#{model}" do
        before { skip_without_cassette_or_key(provider_key(provider)) }

        let(:provider) { provider }
        let(:model) { model }

        it_behaves_like 'a search tool', 'order lookup tool'
      end
    end
  end

  describe 'on a provider without tool search' do
    model = model_for(:gemini, :search_tool)

    context "with gemini/#{model}" do
      before { skip_without_cassette_or_key('GEMINI_API_KEY') }

      let(:provider) { :gemini }
      let(:model) { model }

      it_behaves_like 'a search tool', 'order lookup'
    end
  end
end
