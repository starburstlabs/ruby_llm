# frozen_string_literal: true

require 'rails_helper'

RSpec.describe RubyLLM::ActiveRecord::ActsAs do
  include_context 'with configured RubyLLM'

  before(:all) do # rubocop:disable RSpec/BeforeAfterAll
    ActiveRecord::Migration.suppress_messages do
      %i[billing_chats desk_support_chats fk_only_chats].each do |table|
        ActiveRecord::Migration.create_table table, force: true do |t|
          t.references :ruby_llm_model
          t.boolean :cancelled, null: false, default: false
          t.timestamps
        end
      end

      %i[billing_messages desk_support_messages fk_only_messages].each do |table|
        ActiveRecord::Migration.create_table table, force: true do |t|
          t.references :chat
          t.string :role
          t.text :content
          t.boolean :cache_until_here, null: false, default: false
          t.timestamps
        end
      end

      %i[billing_tool_calls desk_support_tool_calls].each do |table|
        ActiveRecord::Migration.create_table table, force: true do |t|
          t.references :message, polymorphic: true, null: false
          t.references :result, polymorphic: true
          t.string :tool_call_id, null: false
          t.string :provider_call_id
          t.string :name, null: false
          t.string :namespace
          t.text :thought_signature
          t.boolean :remote, null: false, default: false
          t.json :arguments, default: {}
          t.string :approval
          t.json :mcp_state
          t.json :mcp_result
          t.datetime :claimed_until
          t.timestamps
        end
      end

      ActiveRecord::Migration.create_table :fk_only_tool_calls, force: true do |t|
        t.references :message, null: false
        t.references :result
        t.string :tool_call_id, null: false
        t.string :name, null: false
        t.json :arguments, default: {}
        t.timestamps
      end
    end
  end

  after(:all) do # rubocop:disable RSpec/BeforeAfterAll
    ActiveRecord::Migration.suppress_messages do
      %i[
        fk_only_tool_calls fk_only_messages fk_only_chats
        desk_support_tool_calls desk_support_messages desk_support_chats
        billing_tool_calls billing_messages billing_chats
      ].each do |table|
        ActiveRecord::Migration.drop_table table, if_exists: true
      end
    end
  end

  # rubocop:disable Lint/ConstantDefinitionInBlock, RSpec/LeakyConstantDeclaration
  module Billing
    def self.table_name_prefix = 'billing_'

    class ToolCall < ActiveRecord::Base
      include RubyLLM::ActiveRecord::ToolCallMethods

      belongs_to :message, polymorphic: true
      belongs_to :result, polymorphic: true, optional: true
    end

    class Message < ActiveRecord::Base
      acts_as_message chat_class: 'Billing::Chat', tool_call_class: 'Billing::ToolCall'
    end

    class Chat < ActiveRecord::Base
      acts_as_chat message_class: 'Billing::Message'
    end
  end

  module DeskSupport
    def self.table_name_prefix = 'desk_support_'

    class ToolCall < ActiveRecord::Base
      include RubyLLM::ActiveRecord::ToolCallMethods

      belongs_to :message, polymorphic: true
      belongs_to :result, polymorphic: true, optional: true
    end

    class Message < ActiveRecord::Base
      acts_as_message chat_class: 'DeskSupport::Chat', tool_call_class: DeskSupport::ToolCall
    end

    class Chat < ActiveRecord::Base
      acts_as_chat message_class: 'DeskSupport::Message'
    end
  end

  module ForeignKeyOnly
    class ToolCall < ActiveRecord::Base
      self.table_name = 'fk_only_tool_calls'
      include RubyLLM::ActiveRecord::ToolCallMethods

      belongs_to :message, class_name: 'ForeignKeyOnly::Message'
      belongs_to :result, class_name: 'ForeignKeyOnly::Message', optional: true
    end

    class Message < ActiveRecord::Base
      self.table_name = 'fk_only_messages'

      has_many :ruby_llm_tool_calls, -> { order(:created_at, :id) },
               class_name: 'ForeignKeyOnly::ToolCall', foreign_key: :message_id, dependent: :destroy
      has_one :ruby_llm_parent_tool_call,
              class_name: 'ForeignKeyOnly::ToolCall', foreign_key: :result_id, dependent: :nullify

      acts_as_message chat_class: 'ForeignKeyOnly::Chat', chat_foreign_key: :chat_id,
                      tool_call_class: 'ForeignKeyOnly::ToolCall'
    end

    class Chat < ActiveRecord::Base
      self.table_name = 'fk_only_chats'
      acts_as_chat message_class: 'ForeignKeyOnly::Message', messages_foreign_key: :chat_id
    end
  end
  # rubocop:enable Lint/ConstantDefinitionInBlock, RSpec/LeakyConstantDeclaration

  let(:lookup) do
    Class.new(RubyLLM::Tool) do
      def self.name = 'CustomLookup'
      def name = 'lookup'
      def execute = 'ok'
    end
  end

  let(:refund) do
    Class.new(RubyLLM::Tool) do
      def self.name = 'CustomRefund'
      requires_approval
      def name = 'refund'
      def execute = 'refunded'
    end
  end

  def done
    RubyLLM::Message.new(role: :assistant, content: 'Done', input_tokens: 1, output_tokens: 1)
  end

  it 'defaults tool_call_class to RubyLLM::ActiveRecord::ToolCall and keeps acts_as_tool_call absent' do
    expect(Message.tool_call_class).to eq('RubyLLM::ActiveRecord::ToolCall')
    expect(Billing::Message.tool_call_class).to eq('Billing::ToolCall')
    expect(DeskSupport::Message.tool_call_class).to eq('DeskSupport::ToolCall')
    expect(ActiveRecord::Base).not_to respond_to(:acts_as_tool_call)
  end

  it 'isolates multiple custom chat/message/tool-call families in the same application' do
    baseline = RubyLLM::ActiveRecord::ToolCall.count

    billing_chat = Billing::Chat.create!(model: model_for(:openai)).with_tools(lookup, refund)
    support_chat = DeskSupport::Chat.create!(model: model_for(:openai)).with_tools(lookup, refund)

    billing_call = RubyLLM::ToolCall.new(id: 'call_bill', name: 'lookup', arguments: {})
    support_call = RubyLLM::ToolCall.new(id: 'call_supp', name: 'refund', arguments: {})

    allow(billing_chat.to_llm.provider).to receive(:complete).and_return(
      RubyLLM::Message.new(role: :assistant, content: '', tool_calls: { billing_call.id => billing_call }),
      done
    )
    billing_chat.ask('Check billing')

    support_chat.add_message(role: :user, content: 'Refund ticket')
    support_chat.add_message(
      RubyLLM::Message.new(role: :assistant, content: '', tool_calls: { support_call.id => support_call })
    )
    allow(support_chat.to_llm.provider).to receive(:complete).and_return(done)
    support_chat.complete

    expect(Billing::ToolCall.count).to eq(1)
    expect(DeskSupport::ToolCall.count).to eq(1)
    expect(Billing::ToolCall.sole.result.content).to eq('ok')
    expect(support_chat.pending_questions.map(&:id)).to eq(['call_supp'])
    expect(billing_chat.pending_questions).to be_empty
    expect(RubyLLM::ActiveRecord::ToolCall.count).to eq(baseline)
  end

  it 'supports non-polymorphic pre-declared associations alongside tool_call_class:' do
    baseline = RubyLLM::ActiveRecord::ToolCall.count
    chat = ForeignKeyOnly::Chat.create!(model: model_for(:openai)).with_tools(lookup)
    call = RubyLLM::ToolCall.new(id: 'call_fk', name: 'lookup', arguments: {})

    allow(chat.to_llm.provider).to receive(:complete).and_return(
      RubyLLM::Message.new(role: :assistant, content: '', tool_calls: { call.id => call }),
      done
    )

    chat.ask('Lookup')

    row = ForeignKeyOnly::ToolCall.sole
    expect(row.message).to be_a(ForeignKeyOnly::Message)
    expect(row.result.content).to eq('ok')
    expect(RubyLLM::ActiveRecord::ToolCall.count).to eq(baseline)
  end

  it 'persists and coerces malformed JSON arguments via ToolCallMethods on a custom model' do
    chat = Billing::Chat.create!(model: model_for(:openai)).with_tools(lookup)
    malformed = RubyLLM::ToolCall.new(id: 'call_bad_json', name: 'lookup', malformed_arguments: '{"broken":')

    chat.add_message(role: :user, content: 'Bad args')
    chat.add_message(
      RubyLLM::Message.new(role: :assistant, content: '', tool_calls: { malformed.id => malformed })
    )

    row = Billing::ToolCall.find_by!(tool_call_id: 'call_bad_json')
    expect(row.arguments).to eq({})
    expect(row.malformed_arguments).to eq('{"broken":')
    expect(row.to_llm).to have_attributes(arguments: {}, malformed_arguments: '{"broken":')
  end

  it 'allows a subclass to override tool_call_class while keeping inherited custom associations' do
    parent_message = stub_const('ParentToolCallMessage', Class.new(ActiveRecord::Base) do
      self.table_name = 'billing_messages'
      acts_as_message chat_class: 'Billing::Chat'
    end)

    child_override = stub_const('ChildToolCallMessage', Class.new(parent_message) do
      acts_as_message chat_class: 'Billing::Chat', tool_call_class: 'Billing::ToolCall'
    end)

    abstract_base = stub_const('AbstractToolCallMessage', Class.new(ActiveRecord::Base) do
      self.abstract_class = true
      has_many :ruby_llm_tool_calls, -> { order(:created_at, :id) },
               class_name: 'ForeignKeyOnly::ToolCall', foreign_key: :message_id, dependent: :destroy
      has_one :ruby_llm_parent_tool_call,
              class_name: 'ForeignKeyOnly::ToolCall', foreign_key: :result_id, dependent: :nullify
    end)

    inherited_default = stub_const('InheritedDefaultToolCallMessage', Class.new(abstract_base) do
      self.table_name = 'fk_only_messages'
      acts_as_message chat_class: 'ForeignKeyOnly::Chat', chat_foreign_key: :chat_id
    end)

    inherited_matching = stub_const('InheritedMatchingToolCallMessage', Class.new(abstract_base) do
      self.table_name = 'fk_only_messages'
      acts_as_message chat_class: 'ForeignKeyOnly::Chat', chat_foreign_key: :chat_id,
                      tool_call_class: 'ForeignKeyOnly::ToolCall'
    end)

    expect(parent_message.reflect_on_association(:ruby_llm_tool_calls).klass)
      .to eq(RubyLLM::ActiveRecord::ToolCall)
    expect(child_override.reflect_on_association(:ruby_llm_tool_calls).klass)
      .to eq(Billing::ToolCall)
    expect(child_override.reflect_on_association(:ruby_llm_parent_tool_call).klass)
      .to eq(Billing::ToolCall)
    expect(inherited_default.reflect_on_association(:ruby_llm_tool_calls).type).to be_nil
    expect(inherited_default.reflect_on_association(:ruby_llm_tool_calls).klass)
      .to eq(ForeignKeyOnly::ToolCall)
    expect(inherited_matching.reflect_on_association(:ruby_llm_tool_calls).type).to be_nil
    expect(inherited_matching.reflect_on_association(:ruby_llm_tool_calls).klass)
      .to eq(ForeignKeyOnly::ToolCall)
  end
end
