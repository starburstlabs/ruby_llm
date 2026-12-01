# frozen_string_literal: true

require 'rails_helper'
require_relative '../../support/query_helpers'

RSpec.describe RubyLLM::ActiveRecord::ChatMethods do
  include_context 'with configured RubyLLM'

  before(:all) do # rubocop:disable RSpec/BeforeAfterAll
    ActiveRecord::Migration.suppress_messages do
      ActiveRecord::Migration.create_table :seam_chats, force: true do |t|
        t.references :ruby_llm_model
        t.string :claim_token
        t.datetime :claimed_until
        t.boolean :cancelled, null: false, default: false
        t.timestamps
      end

      ActiveRecord::Migration.create_table :seam_messages, force: true do |t|
        t.references :chat
        t.string :role
        t.text :content
        t.boolean :cache_until_here, null: false, default: false
        t.timestamps
      end

      ActiveRecord::Migration.create_table :seam_tool_calls, force: true do |t|
        t.references :message, null: false
        t.references :result
        t.string :tool_call_id, null: false
        t.string :name, null: false
        t.string :namespace
        t.string :provider_call_id
        t.text :thought_signature
        t.boolean :remote, null: false, default: false
        t.json :arguments, default: {}
        t.string :approval
        t.json :mcp_state
        t.json :mcp_result
        t.datetime :claimed_until
        t.timestamps
      end

      ActiveRecord::Migration.create_table :seam_minimal_chats, force: true do |t|
        t.references :ruby_llm_model
        t.boolean :cancelled, null: false, default: false
        t.timestamps
      end

      ActiveRecord::Migration.create_table :seam_minimal_messages, force: true do |t|
        t.references :chat
        t.string :role
        t.text :content
        t.boolean :cache_until_here, null: false, default: false
        t.timestamps
      end

      ActiveRecord::Migration.create_table :seam_minimal_tool_calls, force: true do |t|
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
        seam_minimal_tool_calls seam_minimal_messages seam_minimal_chats
        seam_tool_calls seam_messages seam_chats
      ].each do |table|
        ActiveRecord::Migration.drop_table table, if_exists: true
      end
    end
  end

  # rubocop:disable Lint/ConstantDefinitionInBlock, RSpec/LeakyConstantDeclaration
  module SeamNonPolymorphic
    class ToolCall < ActiveRecord::Base
      self.table_name = 'seam_tool_calls'

      belongs_to :message, class_name: 'SeamNonPolymorphic::Message'
      belongs_to :result, class_name: 'SeamNonPolymorphic::Message', optional: true

      def to_llm
        RubyLLM::ToolCall.new(
          id: tool_call_id,
          provider_call_id: self[:provider_call_id],
          name: name,
          namespace: self[:namespace],
          arguments: arguments.is_a?(Hash) ? arguments : {},
          malformed_arguments: (self[:arguments] if self[:arguments].is_a?(String)),
          thought_signature: self[:thought_signature],
          remote: self[:remote]
        )
      end

      def running?
        (result_id.nil? && has_attribute?(:claimed_until) && claimed_until&.future?) || false
      end

      def paused?
        has_attribute?(:mcp_state) && mcp_state.present?
      end
    end

    class Message < ActiveRecord::Base
      self.table_name = 'seam_messages'

      has_many :ruby_llm_tool_calls, -> { order(:created_at, :id) },
               class_name: 'SeamNonPolymorphic::ToolCall',
               foreign_key: :message_id,
               dependent: :destroy
      has_one :ruby_llm_parent_tool_call,
              class_name: 'SeamNonPolymorphic::ToolCall',
              foreign_key: :result_id,
              dependent: :nullify

      acts_as_message chat: :chat, chat_class: 'SeamNonPolymorphic::Chat', chat_foreign_key: :chat_id
    end

    class Chat < ActiveRecord::Base
      self.table_name = 'seam_chats'

      acts_as_chat messages: :messages, message_class: 'SeamNonPolymorphic::Message',
                   messages_foreign_key: :chat_id
    end
  end

  module SeamMinimal
    class ToolCall < RubyLLM::ActiveRecord::ToolCall
      self.table_name = 'seam_minimal_tool_calls'

      belongs_to :message, class_name: 'SeamMinimal::Message'
      belongs_to :result, class_name: 'SeamMinimal::Message', optional: true
    end

    class Message < ActiveRecord::Base
      self.table_name = 'seam_minimal_messages'

      has_many :ruby_llm_tool_calls, -> { order(:created_at, :id) },
               class_name: 'SeamMinimal::ToolCall',
               foreign_key: :message_id,
               dependent: :destroy
      has_one :ruby_llm_parent_tool_call,
              class_name: 'SeamMinimal::ToolCall',
              foreign_key: :result_id,
              dependent: :nullify

      acts_as_message chat: :chat, chat_class: 'SeamMinimal::Chat', chat_foreign_key: :chat_id
    end

    class Chat < ActiveRecord::Base
      self.table_name = 'seam_minimal_chats'

      acts_as_chat messages: :messages, message_class: 'SeamMinimal::Message',
                   messages_foreign_key: :chat_id
    end
  end
  # rubocop:enable Lint/ConstantDefinitionInBlock, RSpec/LeakyConstantDeclaration

  let(:weather) do
    Class.new(RubyLLM::Tool) do
      def self.name = 'SeamWeather'
      def name = 'weather'
      def execute = 'sunny'
    end
  end

  let(:refund) do
    Class.new(RubyLLM::Tool) do
      def self.name = 'SeamRefund'
      requires_approval
      def name = 'refund'
      def execute = 'refunded'
    end
  end

  let(:seat) do
    Class.new(RubyLLM::Tool) do
      def self.name = 'SeamSeat'
      def name = 'seat'
      def execute = "Seat #{ask('Window or aisle?', choices: %w[window aisle]) || 'declined'}"
    end
  end

  def done
    RubyLLM::Message.new(role: :assistant, content: 'Done', input_tokens: 1, output_tokens: 1)
  end

  def tool_call(name, id: "call_#{SecureRandom.hex(4)}", **attrs)
    RubyLLM::ToolCall.new(id:, name:, arguments: {}, **attrs)
  end

  describe 'pre-declared non-polymorphic tool call associations' do
    it 'preserves pre-declared associations without overwriting or duplicating callbacks' do
      reflection = SeamNonPolymorphic::Message.reflect_on_association(:ruby_llm_tool_calls)
      parent_reflection = SeamNonPolymorphic::Message.reflect_on_association(:ruby_llm_parent_tool_call)

      expect(reflection.klass).to eq(SeamNonPolymorphic::ToolCall)
      expect(reflection.type).to be_nil
      expect(parent_reflection.klass).to eq(SeamNonPolymorphic::ToolCall)
      expect(parent_reflection.type).to be_nil
      expect(SeamNonPolymorphic::Message._destroy_callbacks.count).to eq(Message._destroy_callbacks.count)

      chat = SeamNonPolymorphic::Chat.create!(model: model_for(:openai))
      expect(chat.tool_call_model).to eq(SeamNonPolymorphic::ToolCall)

      assistant = chat.messages.create!(role: :assistant, content: '')
      tool_message = chat.messages.create!(role: :tool, content: 'ok')
      row = assistant.ruby_llm_tool_calls.create!(
        tool_call_id: "call_cb_#{SecureRandom.hex(4)}",
        name: 'weather',
        arguments: {},
        result: tool_message
      )

      updates = QueryHelpers.matching(/UPDATE ["`]seam_tool_calls["`]/i) { tool_message.destroy! }
      expect(updates.size).to eq(1)
      expect(row.reload.result_id).to be_nil
    end

    it 'executes tools, deduplicates reused IDs, and links results without touching ruby_llm_tool_calls' do
      chat = SeamNonPolymorphic::Chat.create!(model: model_for(:openai)).with_tools(weather)
      call = tool_call('weather')
      allow(chat.to_llm.provider).to receive(:complete).and_return(
        RubyLLM::Message.new(role: :assistant, content: '', tool_calls: { call.id => call }),
        done
      )

      expect { chat.ask('Weather?') }.not_to change(RubyLLM::ActiveRecord::ToolCall, :count)

      row = chat.messages.find_by!(role: 'assistant').ruby_llm_tool_calls.sole
      tool_message = chat.messages.find_by!(role: 'tool')
      expect(row.name).to eq('weather')
      expect(row.result).to eq(tool_message)
      expect(tool_message.parent_tool_call.id).to eq(row.tool_call_id)

      reused = tool_call('weather', id: row.tool_call_id)
      expect do
        duplicate_message = chat.add_message(
          RubyLLM::Message.new(role: :assistant, content: '', tool_calls: { reused.id => reused })
        )
        expect(duplicate_message.ruby_llm_tool_calls.sole.tool_call_id).not_to eq(row.tool_call_id)
      end.not_to change(RubyLLM::ActiveRecord::ToolCall, :count)
    end

    it 'handles approvals, remembering, decline notes, and running-call checks on the custom model' do
      baseline = RubyLLM::ActiveRecord::ToolCall.count
      chat = SeamNonPolymorphic::Chat.create!(model: model_for(:openai)).with_tools(refund)
      first = tool_call('refund')
      second = tool_call('refund')
      unknown = tool_call('refund')
      chat.add_message(role: :user, content: 'Refund both')
      chat.add_message(RubyLLM::Message.new(role: :assistant, content: '', tool_calls: { first.id => first }))
      allow(chat.to_llm.provider).to receive(:complete).and_return(done)

      chat.complete
      expect(chat.pending_questions.map(&:id)).to eq([first.id])
      expect(chat.tool_call_running_elsewhere?(unknown)).to be(false)
      expect(chat.persisted_decline_note(unknown)).to be_nil

      SeamNonPolymorphic::ToolCall.find_by!(tool_call_id: first.id).update!(claimed_until: 1.minute.from_now)
      expect(chat.tool_call_running_elsewhere?(first)).to be(true)
      expect { chat.decline(first.id, 'Too late') }.to raise_error(RubyLLM::ToolCallRunningError)

      SeamNonPolymorphic::ToolCall.find_by!(tool_call_id: first.id).update!(claimed_until: nil)
      chat.decline(first.id, 'Not authorized')
      expect(chat.persisted_decline_note(first)).to eq('Not authorized')

      chat.complete
      expect(SeamNonPolymorphic::ToolCall.find_by!(tool_call_id: first.id).result.content).to include('Not authorized')

      chat.add_message(RubyLLM::Message.new(role: :assistant, content: '', tool_calls: { second.id => second }))
      chat.approve(second.id, remember: true)
      expect(chat.persisted_remembered_tool?(second)).to be(true)

      third = tool_call('refund')
      chat.add_message(RubyLLM::Message.new(role: :assistant, content: '', tool_calls: { third.id => third }))
      expect(chat.pending_questions).to be_empty

      unmarked = tool_call('refund')
      msg = chat.messages.create!(role: :assistant, content: '')
      msg.ruby_llm_tool_calls.create!(tool_call_id: unmarked.id, name: 'refund', arguments: {}, approval: nil)
      chat.decline(unmarked.id)
      expect(SeamNonPolymorphic::ToolCall.find_by!(tool_call_id: unmarked.id).approval).to eq('denied')
      expect(RubyLLM::ActiveRecord::ToolCall.count).to eq(baseline)
    end

    it 'handles tool questions, answers, and lease renewal heartbeat on the custom model' do
      stub_const('RubyLLM::ActiveRecord::RunClaims::CLAIM_LEASE', 2)
      stub_const('RubyLLM::ActiveRecord::RunClaims::CLAIM_RENEWAL', 0.1)

      baseline = RubyLLM::ActiveRecord::ToolCall.count
      chat = SeamNonPolymorphic::Chat.create!(model: model_for(:openai)).with_tools(seat)
      call = tool_call('seat')
      chat.add_message(role: :user, content: 'Pick a seat')
      chat.add_message(RubyLLM::Message.new(role: :assistant, content: '', tool_calls: { call.id => call }))
      allow(chat.to_llm.provider).to receive(:complete).and_return(done)

      chat.complete
      question = chat.pending_questions.sole
      expect(question.message).to eq('Window or aisle?')

      reloaded = SeamNonPolymorphic::Chat.find(chat.id)
      reloaded.answer(question.id, 'window')
      reloaded.with_tools(seat)
      allow(reloaded.to_llm.provider).to receive(:complete).and_return(done)
      reloaded.complete

      row = SeamNonPolymorphic::ToolCall.find_by!(tool_call_id: call.id)
      expect(row.result.content).to eq('Seat window')
      expect(RubyLLM::ActiveRecord::ToolCall.count).to eq(baseline)
    end

    it 'renews tool call leases via ClaimHeartbeat on the custom model' do
      stub_const('RubyLLM::ActiveRecord::RunClaims::CLAIM_LEASE', 1)
      stub_const('RubyLLM::ActiveRecord::RunClaims::CLAIM_RENEWAL', 0.05)

      call = tool_call('slow')
      call_id = call.id
      observed = {}
      slow_tool = Class.new(RubyLLM::Tool) do
        def self.name = 'SeamSlow'
        def name = 'slow'

        define_method(:execute) do
          observed[:initial] = SeamNonPolymorphic::ToolCall.uncached do
            SeamNonPolymorphic::ToolCall.find_by!(tool_call_id: call_id).claimed_until
          end
          deadline = Process.clock_gettime(Process::CLOCK_MONOTONIC) + 2.5
          loop do
            current = SeamNonPolymorphic::ToolCall.uncached do
              SeamNonPolymorphic::ToolCall.find_by!(tool_call_id: call_id).claimed_until
            end
            observed[:renewed] = current
            break if current > observed[:initial] || Process.clock_gettime(Process::CLOCK_MONOTONIC) >= deadline

            sleep 0.05
          end
          'finished'
        end
      end

      allow(RubyLLM::ActiveRecord::ClaimHeartbeat).to receive(:new).and_call_original

      baseline = RubyLLM::ActiveRecord::ToolCall.count
      chat = SeamNonPolymorphic::Chat.create!(model: model_for(:openai)).with_tools(slow_tool)
      chat.add_message(role: :user, content: 'Run slowly')
      chat.add_message(RubyLLM::Message.new(role: :assistant, content: '', tool_calls: { call.id => call }))
      allow(chat.to_llm.provider).to receive(:complete).and_return(done)

      chat.complete

      expect(RubyLLM::ActiveRecord::ClaimHeartbeat)
        .to have_received(:new).with([SeamNonPolymorphic::Chat, SeamNonPolymorphic::ToolCall], anything)
      expect(observed[:renewed]).to be > observed[:initial]

      row = SeamNonPolymorphic::ToolCall.find_by!(tool_call_id: call.id)
      expect(row.result.content).to eq('finished')
      expect(row.claimed_until).to be_nil
      expect(RubyLLM::ActiveRecord::ToolCall.count).to eq(baseline)
    end

    it 'destroys custom tool calls cleanly when the chat is destroyed' do
      chat = SeamNonPolymorphic::Chat.create!(model: model_for(:openai))
      message = chat.messages.create!(role: :assistant, content: '')
      message.ruby_llm_tool_calls.create!(tool_call_id: 'call_cleanup', name: 'weather', arguments: {})

      expect { chat.destroy! }.to change(SeamNonPolymorphic::ToolCall, :count).by(-1)
    end
  end

  describe 'minimal tool call table without optional columns' do
    it 'persists tool calls, executes tools, and degrades optional features cleanly' do
      baseline = RubyLLM::ActiveRecord::ToolCall.count
      chat = SeamMinimal::Chat.create!(model: model_for(:openai)).with_tools(weather, refund)
      rich_call = tool_call(
        'weather',
        provider_call_id: 'prov_1',
        namespace: 'meteo',
        remote: true,
        thought_signature: 'sig_123'
      )
      approval_call = tool_call('refund')
      chat.add_message(role: :user, content: 'Run')
      chat.add_message(
        RubyLLM::Message.new(role: :assistant, content: '', tool_calls: { rich_call.id => rich_call })
      )

      saved = SeamMinimal::ToolCall.find_by!(tool_call_id: rich_call.id)
      expect(saved.to_llm).to have_attributes(
        id: rich_call.id,
        name: 'weather',
        namespace: nil,
        thought_signature: nil,
        remote?: false
      )
      expect(chat.pending_questions).to eq([])
      expect(chat.persisted_remembered_tool?(rich_call)).to be(false)
      expect(chat.persisted_tool_call_approval(rich_call)).to be_nil
      expect(chat.persisted_decline_note(rich_call)).to be_nil
      expect(chat.record_persisted_decline_note(rich_call.id, 'nope')).to be_nil
      expect(chat.settle_persisted_input(rich_call) { |s| s }).to be_nil
      expect(chat.approve(rich_call.id)).to eq(chat)
      expect(chat.decline(rich_call.id)).to eq(chat)

      state = RubyLLM::ActiveRecord::ChatToolCallState.new(chat)
      expect(state.input(rich_call)).to be_nil
      expect(state.record_input(rich_call, { 'requests' => [] })).to be_nil

      chat.add_message(
        RubyLLM::Message.new(role: :assistant, content: '', tool_calls: { approval_call.id => approval_call })
      )
      expect(SeamMinimal::ToolCall.find_by!(tool_call_id: approval_call.id).name).to eq('refund')

      run_chat = SeamMinimal::Chat.create!(model: model_for(:openai)).with_tools(weather)
      run_call = tool_call('weather')
      allow(run_chat.to_llm.provider).to receive(:complete).and_return(
        RubyLLM::Message.new(role: :assistant, content: '', tool_calls: { run_call.id => run_call }),
        done
      )

      run_chat.ask('Weather?')
      run_row = run_chat.messages.find_by!(role: 'assistant').ruby_llm_tool_calls.sole
      expect(run_row.result.content).to eq('sunny')
      expect(RubyLLM::ActiveRecord::ToolCall.count).to eq(baseline)
    end
  end
end
