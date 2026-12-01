# frozen_string_literal: true

require 'active_support/concern'
require 'ruby_llm/active_record/payload_helpers'

module RubyLLM
  module ActiveRecord
    # Behavior for a persisted tool call record: conversion to
    # RubyLLM::ToolCall, Hash coercion for malformed arguments, and
    # running/paused state predicates. ToolCall includes this module;
    # include it in a custom model passed to +acts_as_message tool_call_class:+.
    #
    #   class SupportToolCall < ApplicationRecord
    #     include RubyLLM::ActiveRecord::ToolCallMethods
    #
    #     belongs_to :message, polymorphic: true
    #     belongs_to :result, polymorphic: true, optional: true
    #   end
    #
    module ToolCallMethods
      extend ActiveSupport::Concern
      include PayloadHelpers

      # Returns this row as a RubyLLM::ToolCall.
      def to_llm
        RubyLLM::ToolCall.new(
          id: tool_call_id,
          provider_call_id: self[:provider_call_id],
          name: name,
          namespace: self[:namespace],
          arguments: arguments,
          malformed_arguments: malformed_arguments,
          thought_signature: self[:thought_signature],
          remote: self[:remote] || false
        )
      end

      # Returns the arguments the model passed, as a Hash, or an empty Hash
      # when the model's text was not a JSON object.
      def arguments
        value = self[:arguments]
        value.is_a?(Hash) ? value : {}
      end

      def malformed_arguments # :nodoc:
        value = self[:arguments]
        value if value.is_a?(String)
      end

      # Returns whether a process is running this tool call: it has no
      # result yet and its claim has not expired. The process running it
      # keeps renewing the claim, which expires within a minute of that
      # process dying.
      def running?
        (result_id.nil? && has_attribute?(:claimed_until) && claimed_until&.future?) || false
      end

      # Returns whether the call waits on a task or on questions it asked.
      def paused?
        has_attribute?(:mcp_state) && mcp_state.present?
      end

      def tool_error_message # :nodoc:
        payload_error_message(arguments)
      end
    end
  end
end
