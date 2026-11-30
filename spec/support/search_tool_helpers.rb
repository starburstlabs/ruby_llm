# frozen_string_literal: true

RSpec.shared_context 'with a search tool' do
  include_context 'with configured RubyLLM'

  before do
    stub_const('FindTools', Class.new(RubyLLM::Tool) do
      description 'Finds tools for a task'
      searches_tools
      attr_accessor :result
      attr_reader :queries

      def initialize
        super
        @result = RubyLLM::ToolSearchResults.new(:lookup_order)
        @queries = []
      end

      def execute(query:)
        @queries << query
        result
      end
    end)
    stub_const('LookupOrder', Class.new(RubyLLM::Tool) do
      description 'Looks up an order'
      def execute(order_id:) = "Order #{order_id} shipped"
    end)
  end

  let(:search_tool) { FindTools.new }
  let(:target) { LookupOrder.new }
  let(:lookup_definition) do
    { type: 'function', name: 'lookup_order', description: 'Looks up an order', parameters: target.parameters_schema,
      strict: false, defer_loading: true }
  end

  def fixture(provider, step)
    JSON.parse(File.read(File.expand_path("../fixtures/tool_search/#{provider}_#{step}.json", __dir__)))
  end

  def client_search_item(call_id: 'search_1', arguments: { 'query' => 'orders' })
    { 'type' => 'tool_search_call', 'execution' => 'client', 'id' => 'item_1', 'call_id' => call_id,
      'arguments' => arguments, 'status' => 'completed' }
  end

  def search_call_item
    { type: 'tool_search_call', execution: 'client', call_id: 'search_1', status: 'completed',
      arguments: { 'query' => 'orders' } }
  end

  def search_output(call_id: 'search_1', tools: [lookup_definition])
    { type: 'tool_search_output', execution: 'client', call_id:, status: 'completed', tools: }
  end

  def pending_search_message(raw: nil, name: 'tool_search', namespace: nil, call_id: 'search_1')
    call = RubyLLM::ToolCall.new(id: call_id, name:, namespace:, arguments: { 'query' => 'orders' })
    RubyLLM::Message.new(role: :assistant, content: nil, tool_calls: { call.id => call }, raw_content: raw)
  end

  def search_result_message(result = RubyLLM::ToolSearchResults.new(:lookup_order), call_id: 'search_1')
    content, = RubyLLM::Tool.split_result(result)
    RubyLLM::Message.new(role: :tool, content:, tool_call_id: call_id)
  end

  def responses_body(output)
    { 'output' => output, 'model' => model_for(:openai), 'status' => 'completed', 'usage' => {} }
  end

  def json_response(body)
    { status: 200, headers: { 'Content-Type' => 'application/json' }, body: JSON.generate(body) }
  end
end
