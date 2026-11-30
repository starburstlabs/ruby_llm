# frozen_string_literal: true

require 'spec_helper'
require_relative '../support/search_tool_helpers'

RSpec.describe RubyLLM::Tool do
  include_context 'with a search tool'

  let(:chat) { RubyLLM.chat(model: model_for(:openai), provider: :openai) }
  let(:misnamed) { 'A tool declared with searches_tools must be named tool_search without a namespace' }

  before do
    stub_const('ToolSearch', Class.new(described_class) do
      description 'Searches an ordinary catalog'
      def execute(query:) = "Ordinary search: #{query}"
    end)
  end

  describe '.searches_tools' do
    it 'names the tool tool_search, whatever its class is named' do
      expect(FindTools.tool_name).to eq('tool_search')
      expect(search_tool.name).to eq('tool_search')
      expect(search_tool.namespace).to be_nil
    end

    it 'renames a tool whose derived name was already read' do
      stub_const('CatalogSearch', Class.new(described_class))
      instance = CatalogSearch.new
      expect(CatalogSearch.tool_name).to eq('catalog_search')

      CatalogSearch.searches_tools

      expect(CatalogSearch.tool_name).to eq('tool_search')
      expect(instance.name).to eq('tool_search')
    end

    it 'passes to subclasses and through the wrappers of a request, leaving other tools alone' do
      stub_const('OrderSearch', Class.new(FindTools))
      stub_const('OrderLookup', Class.new(LookupOrder))
      deferred = RubyLLM::Tool::Deferred.new(OrderSearch.new)

      expect(OrderSearch.new.name).to eq('tool_search')
      expect(deferred.searches_tools?).to be(true)
      expect(RubyLLM::Tool::Flattened.wrap(deferred).searches_tools?).to be(true)
      expect(OrderLookup.new.searches_tools?).to be(false)
      expect(OrderLookup.new.name).to eq('order_lookup')
    end
  end

  describe 'registered with Chat#with_tools' do
    it 'rejects a namespace' do
      FindTools.namespace 'catalog'

      expect { chat.with_tools(search_tool) }.to raise_error(ArgumentError, misnamed)
    end

    it 'rejects an inherited namespace, and accepts one the class clears' do
      stub_const('ApplicationTool', Class.new(described_class) { namespace 'catalog' })
      stub_const('InheritedSearch', Class.new(ApplicationTool) { searches_tools })
      stub_const('ClearedSearch', Class.new(InheritedSearch) { namespace nil })
      cleared = ClearedSearch.new

      expect { chat.with_tools(InheritedSearch) }.to raise_error(ArgumentError, misnamed)
      expect(chat.with_tools(cleared, target, defer: true).tools).to eq(lookup_order: target, tool_search: cleared)
    end

    it 'rejects another name, from the instance or the class' do
      renamed = FindTools.new
      renamed.define_singleton_method(:name) { 'custom_search' }

      expect { chat.with_tools(renamed) }.to raise_error(ArgumentError, misnamed)

      FindTools.define_singleton_method(:tool_name) { 'custom_search' }

      expect { chat.with_tools(FindTools) }.to raise_error(ArgumentError, misnamed)
    end

    it 'rejects a name and a namespace that only join to tool_search' do
      FindTools.namespace 'tool'
      FindTools.define_singleton_method(:tool_name) { 'search' }

      expect(search_tool.qualified_name).to eq('tool_search')
      expect { chat.with_tools(search_tool) }.to raise_error(ArgumentError, misnamed)
    end

    it 'replaces the search tool registered before it' do
      replacement = FindTools.new
      chat.with_tools(search_tool, target, defer: true)

      chat.with_tools(replacement)

      expect(chat.tools).to eq(lookup_order: target, tool_search: replacement)
      expect(chat.deferred_tools).to eq(lookup_order: target)
    end

    it 'is never deferred, by its class, its instance, or the registration' do
      FindTools.defer
      search_tool.defer

      chat.with_tools(search_tool, target, defer: true)

      expect(chat.deferred_tools).to eq(lookup_order: target)
      expect(chat.tools).to eq(lookup_order: target, tool_search: search_tool)
    end

    it 'is never deferred by an Agent that defers its tools' do
      agent = Class.new(RubyLLM::Agent)
      agent.model model_for(:openai), provider: :openai
      agent.tools FindTools, LookupOrder, defer: true

      expect(agent.chat.deferred_tools.keys).to eq([:lookup_order])
      expect(agent.chat.tools.keys).to eq(%i[lookup_order tool_search])
    end
  end

  it 'leaves an ordinary tool named tool_search an ordinary function' do
    chat.with_tools(ToolSearch)
    call = RubyLLM::ToolCall.new(id: 'ordinary_1', name: 'tool_search', arguments: { 'query' => 'orders' })
    chat.add_message(role: :assistant, content: nil, tool_calls: { call.id => call })

    chat.run_tools

    expect(ToolSearch.new.searches_tools?).to be(false)
    expect(chat.render[:tools].map { |tool| tool.slice(:type, :name) })
      .to eq([{ type: 'function', name: 'tool_search' }])
    expect(chat.render[:input].last).to eq(type: 'function_call_output', call_id: 'ordinary_1',
                                           output: 'Ordinary search: orders')
  end
end
